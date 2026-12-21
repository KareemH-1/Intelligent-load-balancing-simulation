
import numpy as np


class DQNRewardCalculator:
    def __init__(
        self,
        success_reward=1.0,
        rejection_penalty=-1.0,
        latency_weight=0.4,
        waiting_weight=0.3,
        resource_weight=0.3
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

        reward = (
            self.success_reward
            - self.latency_weight * latency_penalty
            - self.waiting_weight * waiting_penalty
            - self.resource_weight * resource_penalty
        )

        return float(reward)

    def calculate_rejection_reward(self):
        return float(self.rejection_penalty)
