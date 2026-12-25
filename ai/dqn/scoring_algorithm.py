"""Routing policy with a per-server scoring head."""

import numpy as np

from ai.dqn.reward import DQNRewardCalculator
from ai.dqn.scoring import ScoringAgent, GLOBAL_FEATURES
from ai.dqn.state_builder import DQNStateBuilder
from simulation.algorithms.base_algorithms import BaseAlgorithm
from simulation.request_generator import RequestGenerator


class ScoringDQNAlgorithm(BaseAlgorithm):
    name = "DQN"

    uses_forecast = True

    # The learned router obeys the placement cap and the warm-up stride like
    placement_cap_exempt = False

    def __init__(
        self,
        checkpoint_path=None,
        training=False,
        epsilon=1.0,
        epsilon_decay=0.9995,
        imbalance_weight=0.0,
        learning_rate=0.001,
        backlog_weight=0.5,
        fairness_weight=0.3,
        switch_weight=0.01,
        gamma=0.0,
        stranded_penalty=-1.0,
        latency_weight=0.5,
        latency_cap=3.0,
        relative_reward=True,
        relative_scale=10.0,
        reward_mode="outcome"
    ):
        self.checkpoint_path = checkpoint_path
        self.training = training
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.imbalance_weight = imbalance_weight
        self.backlog_weight = backlog_weight

        self.fairness_weight = fairness_weight

        self.switch_weight = switch_weight

        # gamma is 0: the recorded next state is the current state.
        self.gamma = gamma

        # A request that never starts is charged at the end of the run.
        self.latency_weight = latency_weight
        self.latency_cap = latency_cap
        self.latency_sum = 0.0

        self.stranded_penalty = stranded_penalty
        self.stranded_scored = 0

        # Decomposed return, so the curve shows whether the stranded term is
        # swamping the completion term.
        self.completion_reward_sum = 0.0
        self.completion_reward_count = 0
        self.stranded_reward_sum = 0.0

        self.relative_reward = relative_reward
        self.relative_scale = relative_scale

        # 'state' scores the choice; 'outcome' adds the wait it caused.
        self.reward_mode = reward_mode
        self.learning_rate = learning_rate

        self.agent = None
        self.state_builder = None
        self.reward_calculator = DQNRewardCalculator(
            imbalance_weight=imbalance_weight
        )

        self.pending = {}
        self.ledger = {}
        self.loaded = False

        self.last_choice_vm = None
        self.last_choice_time = None
        self.switch_count = 0

        self.episode_return = 0.0
        self.decisions = 0
        self.spread_total = 0.0
        self.spread_samples = 0

    def on_simulation_start(self, servers, predictor=None, start_timestamp=None):
        self.switch_count = 0
        if predictor is None:
            raise ValueError("The routing policy requires the GRU predictor.")

        self.predictor = predictor
        self.start_timestamp = start_timestamp
        self.server_ids = sorted(servers.keys())

        self.state_builder = DQNStateBuilder(
            servers=servers,
            predictor=predictor,
            request_types=list(RequestGenerator.REQUEST_PROFILES)
        )

        if self.agent is None:
            self.agent = ScoringAgent(
                learning_rate=self.learning_rate,
                epsilon=self.epsilon if self.training else 0.0,
                epsilon_decay=self.epsilon_decay,
                temperature=getattr(self, "temperature", 1.0),
                gamma=self.gamma
            )

        if self.checkpoint_path and not self.loaded:
            self.agent.load(self.checkpoint_path)
            self.loaded = True

        if not self.training:
            self.agent.epsilon = 0.0

        self.pending = {}
        self.ledger = {}

    def build_observation(self, servers, request, timestamp):
        predictions = self.predictor.predict(timestamp)

        ids = sorted(servers.keys())

        matrix = []
        mask = []
        tie = []

        for vm_id in ids:
            server = servers[vm_id]

            matrix.append(
                self.state_builder.build_server_features(
                    server, predictions.get(vm_id), timestamp,
                    is_last_chosen=(vm_id == self.last_choice_vm),
                    request_type=request.request_type
                )
            )

            mask.append(bool(server.is_available and server.is_active))
            tie.append(server.get_load_score(timestamp))

        active = [servers[vm_id] for vm_id in ids if mask[ids.index(vm_id)]]

        request_features = self.state_builder.build_request_features(request)

        cpu_values = [server.get_effective_cpu_usage() for server in active]
        memory_values = [
            server.get_effective_memory_usage_pct() for server in active
        ]

        global_state = list(request_features) + [
            len(active) / max(len(ids), 1),
            sum(
                1 for vm_id in ids
                if servers[vm_id].is_standby and not servers[vm_id].is_active
            ) / max(len(ids), 1),
            (sum(cpu_values) / len(cpu_values) / 100.0) if cpu_values else 0.0,
            (sum(memory_values) / len(memory_values) / 100.0)
            if memory_values else 0.0,
            (ids.index(self.last_choice_vm) / max(len(ids), 1))
            if self.last_choice_vm in ids else 0.0,
            min(
                max(0.0, timestamp - self.last_choice_time)
                if self.last_choice_time is not None else 120.0,
                120.0
            ) / 120.0
        ]

        global_state = global_state[:GLOBAL_FEATURES]

        return (
            np.array(global_state, dtype=np.float32),
            np.array(matrix, dtype=np.float32),
            np.array(mask, dtype=np.bool_),
            tie,
            ids
        )

    def select_server(self, request, servers):
        timestamp = self.start_timestamp + request.arrival_time

        pool = self.servers_reference

        global_state, matrix, mask, tie, ids = self.build_observation(
            pool, request, timestamp
        )

        # Honour the candidate list the engine hands over. This policy used to
        candidate_ids = {server.vm_id for server in servers}
        candidate_mask = np.array(
            [vm_id in candidate_ids for vm_id in ids],
            dtype=np.bool_
        )

        restricted_mask = mask & candidate_mask

        if restricted_mask.any():
            mask = restricted_mask

        index = self.agent.select(global_state, matrix, mask, tie)

        if index is None:
            return None

        if self.training:
            values = self.agent.scores(global_state, matrix)

            valid = values[mask]

            if len(valid) > 1:
                self.spread_total += float(valid.max() - valid.min())
                self.spread_samples += 1

        self.decisions += 1

        selected = pool[ids[index]]

        server_state = selected.get_resource_state()

        completed = [
            server.completed_requests
            for server in pool.values() if server.is_active
        ]

        total = sum(completed)

        if total > 0:
            server_state["completed_share"] = (
                selected.completed_requests / total
            )
            server_state["fair_share"] = 1.0 / max(len(completed), 1)

        queue_position = (
            len(selected.active_requests) + len(selected.request_queue)
        )

        load_values = [s.get_effective_cpu_usage() for s in pool.values()
                       if s.is_active]

        if len(load_values) > 1:
            average_load = sum(load_values) / len(load_values)
            variance = sum(
                (value - average_load) ** 2 for value in load_values
            ) / len(load_values)
            fairness = min(variance / 2500.0, 1.0)
        else:
            fairness = 0.0

        switched = 1.0 if (
            self.last_choice_vm is not None
            and self.last_choice_vm != ids[index]
        ) else 0.0

        if switched:
            self.switch_count += 1

        penalties = []
        chosen_penalty = None

        for position, vm_id in enumerate(ids):
            server = pool[vm_id]

            if not (server.is_available and server.is_active):
                continue

            waiting = (
                len(server.active_requests) + len(server.request_queue) + 1.0
            )

            rate = 1.0

            if server.locality is not None:
                rate = server.locality.speed(
                    server.vm_id, request.request_type, timestamp
                )

            q = waiting / rate
            penalty = q / (q + 1.0)

            penalties.append(penalty)

            if position == index:
                chosen_penalty = penalty

        reference = sum(penalties) / len(penalties) if penalties else 0.0

        if chosen_penalty is None:
            chosen_penalty = reference

        self.last_choice_vm = ids[index]
        self.last_choice_time = timestamp

        self.ledger.setdefault(selected.vm_id, set()).add(request.request_id)

        self.pending[request.request_id] = {
            "request": request,
            "global": global_state,
            "candidates": matrix,
            "action": index,
            "server_state": server_state,
            "backlog": min(queue_position, 20) / 20.0,
            "fairness": fairness,
            "switched": switched,
            "reference": reference,
            "chosen_penalty": chosen_penalty,
            "vm_id": selected.vm_id,
            "arrival": request.arrival_time,
            "exec": float(request.execution_time),
            "gaps": []
        }

        if len(self.pending) > 2000:
            oldest = sorted(self.pending)[0]
            del self.pending[oldest]

        return selected

    def on_request_completed(self, request):
        pending = self.pending.pop(request.request_id, None)

        if pending is None:
            return

        if self.reward_mode == "outcome":
            exec_time = max(pending.get("exec", 1.0), 1e-6)
            p_bar = pending.get("reference", 0.0)

            implied_wait = (
                p_bar / (1.0 - p_bar) * exec_time if p_bar < 1.0 else 0.0
            )

            realised_wait = (
                request.waiting_time
                if request.waiting_time is not None else 0.0
            )

            gap = max(-1.0, min(1.0, (implied_wait - realised_wait) / exec_time))

            machine = pending.get("vm_id")

            for other_id in list(self.ledger.get(machine, ())):
                other = self.pending.get(other_id)

                if other is not None and other["arrival"] < pending["arrival"]:
                    other["gaps"].append(gap)

            self.ledger.get(machine, set()).discard(request.request_id)

            gaps = pending.get("gaps", [])

            r_outcome = sum(gaps) / len(gaps) if gaps else 0.0
            r_state = self.relative_scale * (
                pending["reference"] - pending["chosen_penalty"]
            )

            reward = (
                r_outcome
                + 0.2 * r_state
                - self.switch_weight * pending.get("switched", 0.0)
            )
        elif self.relative_reward:
            reward = (
                self.relative_scale
                * (pending["reference"] - pending["chosen_penalty"])
                - self.switch_weight * pending.get("switched", 0.0)
            )
        else:
            reward = (
                self.reward_calculator.calculate_completion_reward(
                    request, pending["server_state"]
                )
                - self.backlog_weight * pending["backlog"]
                - self.fairness_weight * pending.get("fairness", 0.0)
                - self.switch_weight * pending.get("switched", 0.0)
            )

        if self.latency_weight and request.response_time is not None:
            waiting = request.waiting_time or 0.0
            processing = max(0.0, request.response_time - waiting)
            ratio = min(
                processing / max(request.execution_time, 1e-6),
                self.latency_cap
            )
            latency_charge = self.latency_weight * ratio / self.latency_cap

            reward -= latency_charge
            self.latency_sum += latency_charge

        self.episode_return += reward

        self.completion_reward_sum += float(reward)
        self.completion_reward_count += 1

        if self.training:
            self.agent.remember({
                "global": pending["global"],
                "candidates": pending["candidates"],
                "action": pending["action"],
                "reward": reward,
                "next_global": pending["global"],
                "next_candidates": pending["candidates"],
                "next_mask": np.ones(len(pending["candidates"]), dtype=np.bool_)
            })

            self.completions = getattr(self, "completions", 0) + 1

            if self.completions % 4 == 0:
                self.agent.learn()

            self.agent.decay()

    def on_simulation_end(self):
        # Charge the policy for work it placed and never started.
        if self.training and self.pending:
            for request_id, pending in list(self.pending.items()):
                reward = float(self.stranded_penalty)

                self.episode_return += reward
                self.stranded_reward_sum += reward

                self.agent.remember({
                    "global": pending["global"],
                    "candidates": pending["candidates"],
                    "action": pending["action"],
                    "reward": reward,
                    "next_global": pending["global"],
                    "next_candidates": pending["candidates"],
                    "next_mask": np.ones(
                        len(pending["candidates"]), dtype=np.bool_
                    )
                })

                self.stranded_scored += 1

            self.agent.learn()
            self.agent.decay()

        self.pending = {}
        self.ledger = {}

    def set_pool(self, servers):
        self.servers_reference = servers
