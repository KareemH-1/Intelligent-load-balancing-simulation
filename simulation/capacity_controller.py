"""Learned capacity control: scale out, hold, or scale in.

The routing decision stays with the load balancer. This controller owns the
pool size, which is the decision the forecast can actually improve: acting
before demand arrives is only worth something when capacity takes time to
become useful.
"""

from pathlib import Path

import numpy as np
import torch

from ai.dqn.network import DQNNetwork
from simulation.predictive_resource_manager import PredictiveResourceManager


ACTIONS = ("hold", "scale_out", "scale_in")


class CapacityStateBuilder:
    STATE_SIZE = 9

    def build(self, pressure, servers, steps_since_action, last_action):
        active = [
            server for server in servers.values() if server.is_active
        ]

        idle_standby = sum(
            1
            for server in servers.values()
            if server.is_standby and not server.is_active
        )

        pending = sum(
            len(server.active_requests) + len(server.request_queue)
            for server in servers.values()
        )

        total = max(len(servers), 1)

        state = [
            pressure["workload_cpu_pct"] / 100.0,
            pressure["workload_memory_pct"] / 100.0,
            len(active) / total,
            idle_standby / total,
            min(steps_since_action / 10.0, 1.0),
            min(pending / 100.0, 1.0),
            float(last_action == 0),
            float(last_action == 1),
            float(last_action == 2),
        ]

        return np.array(state, dtype=np.float32)


class LearnedCapacityManager(PredictiveResourceManager):
    """Threshold manager with a learned policy in place of the thresholds."""

    def __init__(
        self,
        predictor,
        checkpoint_path=None,
        training=False,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.999,
        batch_size=32,
        replay_capacity=20000,
        pending_weight=1.0,
        capacity_price=360.0,
        step_seconds=60.0,
        seed=2026,
        scale_out_threshold=25.0,
        scale_in_threshold=15.0,
        cooldown_seconds=600
    ):
        super().__init__(
            predictor=predictor,
            scale_out_threshold=scale_out_threshold,
            scale_in_threshold=scale_in_threshold,
            cooldown_seconds=cooldown_seconds
        )

        self.training = training
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma
        self.batch_size = batch_size
        # One completion point is worth this much reward.
        self.pending_weight = pending_weight
        self.capacity_price = capacity_price
        self.total_requests = 1
        self.step_seconds = step_seconds

        self.random = np.random.default_rng(seed)

        self.state_builder = CapacityStateBuilder()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.network = DQNNetwork(
            CapacityStateBuilder.STATE_SIZE, len(ACTIONS), 64, 32
        ).to(self.device)

        self.target_network = DQNNetwork(
            CapacityStateBuilder.STATE_SIZE, len(ACTIONS), 64, 32
        ).to(self.device)

        self.target_network.load_state_dict(self.network.state_dict())
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=learning_rate
        )

        self.loss_function = torch.nn.SmoothL1Loss()

        self.memory = []
        self.replay_capacity = replay_capacity
        self.learning_steps = 0
        self.loss_history = []

        self.steps_since_action = 99
        self.last_action = 0

        self.previous_state = None
        self.previous_action = None
        self.previous_pending = 0
        self.previous_time = None
        self.previous_server_seconds = 0.0

        self.checkpoint_path = checkpoint_path

        if checkpoint_path and Path(checkpoint_path).exists():
            self.load(checkpoint_path)

    def load(self, path):
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=False
        )

        self.network.load_state_dict(checkpoint["network"])
        self.target_network.load_state_dict(checkpoint["target_network"])

        if self.training and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.epsilon = checkpoint.get("epsilon", self.epsilon)
            self.learning_steps = checkpoint.get("learning_steps", 0)

        if not self.training:
            self.epsilon = 0.0

        return checkpoint

    def save(self, path, extra=None):
        payload = {
            "network": self.network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "learning_steps": self.learning_steps,
            "state_size": CapacityStateBuilder.STATE_SIZE,
            "action_size": len(ACTIONS)
        }

        if extra:
            payload.update(extra)

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def legal_actions(self, servers):
        # The same cooldown the threshold controllers obey, so the comparison
        # is not the learned controller flapping against a damped baseline.
        if (
            self.steps_since_action * self.step_seconds
            < self.cooldown_seconds
        ):
            return [0]

        idle = any(
            server.is_standby and not server.is_active
            for server in servers.values()
        )

        active_standby = any(
            server.is_standby and server.is_active
            for server in servers.values()
        )

        legal = [0]

        if idle:
            legal.append(1)

        if active_standby:
            legal.append(2)

        return legal

    def choose(self, state, legal):
        if self.training and self.random.random() < self.epsilon:
            return int(self.random.choice(legal))

        with torch.no_grad():
            tensor = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            values = self.network(tensor)[0].cpu().numpy()

        mask = np.full(len(ACTIONS), -np.inf)
        mask[legal] = values[legal]

        return int(np.argmax(mask))

    def learn(self):
        if not self.training or len(self.memory) < self.batch_size:
            return None

        batch = self.random.choice(
            len(self.memory), size=self.batch_size, replace=False
        )

        states = torch.as_tensor(
            np.array([self.memory[i][0] for i in batch]),
            dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            np.array([self.memory[i][1] for i in batch]),
            dtype=torch.long, device=self.device
        )
        rewards = torch.as_tensor(
            np.array([self.memory[i][2] for i in batch]),
            dtype=torch.float32, device=self.device
        )
        next_states = torch.as_tensor(
            np.array([self.memory[i][3] for i in batch]),
            dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(
            np.array([self.memory[i][4] for i in batch]),
            dtype=torch.float32, device=self.device
        )

        values = self.network(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():
            targets = rewards + self.gamma * (1 - dones) * (
                self.target_network(next_states).max(dim=1).values
            )

        loss = self.loss_function(values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()

        self.learning_steps += 1
        self.loss_history.append(loss.item())

        if self.learning_steps % 200 == 0:
            self.target_network.load_state_dict(self.network.state_dict())

        return loss.item()

    def evaluate(self, timestamp, servers):
        pressure = self.calculate_pressure(timestamp, servers)

        if self.previous_state is None:
            self.total_requests = max(
                sum(
                    len(server.active_requests)
                    + len(server.request_queue)
                    for server in servers.values()
                ),
                1
            )

        active = sum(
            1 for server in servers.values() if server.is_active
        )

        pending = sum(
            len(server.active_requests) + len(server.request_queue)
            for server in servers.values()
        )

        state = self.state_builder.build(
            pressure, servers, self.steps_since_action, self.last_action
        )

        if self.previous_state is not None:
            elapsed = (
                timestamp - self.previous_time
                if self.previous_time is not None
                else self.step_seconds
            )

            server_seconds = active * elapsed

            capacity_cost = server_seconds / self.capacity_price

            completion_cost = (
                (pending - self.previous_pending)
                / max(self.total_requests, 1)
                * 100.0
            )

            reward = -capacity_cost - self.pending_weight * completion_cost

            self.memory.append((
                self.previous_state,
                self.previous_action,
                reward,
                state,
                0.0
            ))

            if len(self.memory) > self.replay_capacity:
                self.memory.pop(0)

            self.learn()

        legal = self.legal_actions(servers)

        action_index = self.choose(state, legal)

        self.previous_state = state
        self.previous_action = action_index
        self.previous_time = timestamp
        self.previous_pending = pending

        if self.training:
            self.epsilon = max(
                self.epsilon_min, self.epsilon * self.epsilon_decay
            )

        action = ACTIONS[action_index]

        if action != "hold":
            self.steps_since_action = 0
        else:
            self.steps_since_action += 1

        self.last_action = action_index

        return {
            "action": action,
            "reason": f"Learned capacity policy chose {action}",
            **pressure
        }

    def finish_episode(self):
        self.previous_state = None
        self.previous_action = None
        self.previous_time = None


class ReactiveCapacityManager(PredictiveResourceManager):
    """The same threshold rule, reading current load instead of the forecast."""

    def calculate_pressure(self, timestamp, servers):
        forecast = self.predictor

        self.predictor = None

        try:
            return super().calculate_pressure(timestamp, servers)
        finally:
            self.predictor = forecast
