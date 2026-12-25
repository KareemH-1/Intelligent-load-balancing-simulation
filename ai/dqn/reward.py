
import numpy as np


class DQNRewardCalculator:
    def __init__(
        self,
        success_reward=1.0,
        rejection_penalty=-1.0,
        latency_weight=0.4,
        waiting_weight=0.3,
        resource_weight=0.3,
        imbalance_weight=0.0
    ):
        if min(
            latency_weight,
            waiting_weight,
            resource_weight
        ) < 0:
            raise ValueError("Reward weights cannot be negative.")

        total_weight = (
            latency_weight
            + waiting_weight
            + resource_weight
        )

        if not np.isclose(total_weight, 1.0):
            raise ValueError("Reward weights must sum to 1.")

        self.success_reward = success_reward
        self.rejection_penalty = rejection_penalty

        self.latency_weight = latency_weight
        self.waiting_weight = waiting_weight
        self.resource_weight = resource_weight

        if imbalance_weight < 0:
            raise ValueError("Imbalance weight cannot be negative.")

        # Penalises sending work to a server that already carries more than
        # its fair share of the completed requests.
        self.imbalance_weight = imbalance_weight

    def calculate_completion_reward(
        self,
        request,
        server_state_at_assignment
    ):
        if not request.is_completed:
            raise ValueError("Request has not completed.")

        if request.response_time is None or request.waiting_time is None:
            raise ValueError("Request timing information is incomplete.")

        if request.execution_time <= 0:
            raise ValueError("Request execution time must be positive.")

        effective_cpu = server_state_at_assignment["effective_cpu_pct"]
        effective_memory = server_state_at_assignment["effective_memory_pct"]

        if not np.isfinite(effective_cpu) or not np.isfinite(effective_memory):
            raise ValueError("Server resource values must be finite.")

        processing_time = max(
            0.0,
            request.response_time - request.waiting_time
        )

        processing_slowdown = max(
            0.0,
            processing_time - request.execution_time
        )

        latency_penalty = min(
            processing_slowdown / request.execution_time,
            1.0
        )

        waiting_penalty = request.waiting_time / (
            request.waiting_time + request.execution_time
        )

        resource_pressure = max(
            effective_cpu,
            effective_memory
        ) / 100.0

        resource_penalty = float(
            np.clip(resource_pressure, 0.0, 1.0)
        )

        imbalance_penalty = 0.0

        completed_share = server_state_at_assignment.get("completed_share")
        fair_share = server_state_at_assignment.get("fair_share")

        if (
            completed_share is not None
            and fair_share is not None
            and fair_share > 0
        ):
            excess = (completed_share - fair_share) / fair_share

            imbalance_penalty = float(np.clip(excess, 0.0, 1.0))

        reward = (
            self.success_reward
            - self.latency_weight * latency_penalty
            - self.waiting_weight * waiting_penalty
            - self.resource_weight * resource_penalty
            - self.imbalance_weight * imbalance_penalty
        )

        return float(reward)

    def calculate_incomplete_reward(
        self,
        request,
        server_state_at_assignment,
        episode_end_time
    ):
        if request.is_completed:
            raise ValueError("Request has already completed.")

        if request.execution_time <= 0:
            raise ValueError("Request execution time must be positive.")

        if episode_end_time < request.arrival_time:
            raise ValueError("Episode end precedes request arrival.")

        elapsed_time = max(
            0.0,
            episode_end_time - request.arrival_time
        )

        if request.start_time is None:
            completed_work = 0.0
        else:
            if request.remaining_work is None:
                raise ValueError(
                    "Started request has no remaining work value."
                )

            remaining_work = float(
                np.clip(
                    request.remaining_work,
                    0.0,
                    request.execution_time
                )
            )

            completed_work = request.execution_time - remaining_work

        delay = max(
            0.0,
            elapsed_time - completed_work
        )

        delay_penalty = min(
            delay / request.execution_time,
            1.0
        )

        return float(-delay_penalty)

    def calculate_rejection_reward(self):
        return float(self.rejection_penalty)
