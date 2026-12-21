
from pathlib import Path

import torch

from ai.dqn.state_builder import DQNStateBuilder
from ai.dqn.replay_buffer import ReplayBuffer
from ai.dqn.agent import DQNAgent
from ai.dqn.reward import DQNRewardCalculator
from ai.dqn.transition_manager import DQNTransitionManager

from simulation.algorithms.base_algorithms import BaseAlgorithm


class DQNAlgorithm(BaseAlgorithm):
    name = "DQN"

    def __init__(
        self,
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.99995,
        batch_size=64,
        replay_capacity=100000,
        target_update_frequency=1000,
        checkpoint_path=None,
        training=True
    ):
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.replay_capacity = replay_capacity
        self.target_update_frequency = target_update_frequency

        self.checkpoint_path = checkpoint_path
        self.training = training
        self.checkpoint_loaded = False

        self.servers = None
        self.predictor = None
        self.start_timestamp = None

        self.state_builder = None
        self.replay_buffer = None
        self.agent = None
        self.reward_calculator = None
        self.transition_manager = None

    def load_checkpoint(self):
        checkpoint_path = Path(self.checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"DQN checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.agent.device,
            weights_only=True
        )

        if checkpoint["state_size"] != self.agent.state_size:
            raise ValueError("Checkpoint state size does not match.")

        if checkpoint["action_size"] != self.agent.action_size:
            raise ValueError("Checkpoint action size does not match.")

        self.agent.policy_network.load_state_dict(
            checkpoint["policy_network"]
        )

        self.agent.target_network.load_state_dict(
            checkpoint["target_network"]
        )

        if self.training:
            self.agent.optimizer.load_state_dict(
                checkpoint["optimizer"]
            )

            self.agent.epsilon = checkpoint["epsilon"]
            self.agent.learning_steps = checkpoint["learning_steps"]

        else:
            self.agent.epsilon = 0.0
            self.agent.epsilon_min = 0.0

        self.checkpoint_loaded = True

    def on_simulation_start(
        self,
        servers,
        predictor=None,
        start_timestamp=None
    ):
        if predictor is None:
            raise ValueError("DQN requires a GRU predictor.")

        self.servers = servers
        self.predictor = predictor
        self.start_timestamp = start_timestamp

        self.state_builder = DQNStateBuilder(
            servers=self.servers,
            predictor=self.predictor,
            request_types=["light", "medium", "heavy"]
        )

        if self.replay_buffer is None:
            self.replay_buffer = ReplayBuffer(
                capacity=self.replay_capacity
            )

        if self.agent is None:
            self.agent = DQNAgent(
                state_size=self.state_builder.state_size,
                action_size=self.state_builder.action_size,
                replay_buffer=self.replay_buffer,
                learning_rate=self.learning_rate,
                gamma=self.gamma,
                epsilon=self.epsilon,
                epsilon_min=self.epsilon_min,
                epsilon_decay=self.epsilon_decay,
                batch_size=self.batch_size,
                target_update_frequency=self.target_update_frequency
            )

        else:
            if self.agent.state_size != self.state_builder.state_size:
                raise ValueError("DQN state dimensions changed.")

            if self.agent.action_size != self.state_builder.action_size:
                raise ValueError("DQN action dimensions changed.")

        if self.checkpoint_path and not self.checkpoint_loaded:
            self.load_checkpoint()

        self.agent.training_enabled = self.training

        if not self.training:
            self.agent.epsilon = 0.0
            self.agent.epsilon_min = 0.0

        self.reward_calculator = DQNRewardCalculator()

        self.transition_manager = DQNTransitionManager(
            agent=self.agent,
            reward_calculator=self.reward_calculator
        )

    def select_server(self, request, servers):
        if self.state_builder is None:
            raise RuntimeError(
                "DQN must be initialized before selecting a server."
            )

        prediction_timestamp = (
            self.start_timestamp + request.arrival_time
        )

        state, action_mask = self.state_builder.build_state(
            self.servers,
            request,
            prediction_timestamp
        )

        self.transition_manager.observe_decision_state(
            state,
            action_mask
        )

        action = self.agent.select_action(
            state,
            action_mask
        )

        if action is None:
            return None

        vm_id = self.state_builder.get_server_id(action)
        selected_server = self.servers[vm_id]

        server_state = selected_server.get_resource_state()

        self.transition_manager.record_action(
            request=request,
            state=state,
            action=action,
            server_state=server_state
        )

        return selected_server

    def on_request_completed(self, request):
        if self.transition_manager is not None:
            self.transition_manager.record_completion(request)

    def on_simulation_end(self):
        if self.transition_manager is not None:
            self.transition_manager.finish_episode(self.episode_end_time)
