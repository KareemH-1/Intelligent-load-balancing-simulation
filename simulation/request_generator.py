
import random

from simulation.request import Request


class RequestGenerator:
    # Share of arrivals per class, in the same order as REQUEST_PROFILES.
    REQUEST_WEIGHTS = [0.34, 0.24, 0.12, 0.16, 0.14]

    REQUEST_PROFILES = {
        "light": {
            "cpu": (2, 8),
            "memory_mb": (50, 150),
            "execution_time": (2, 8),
        },
        "medium": {
            "cpu": (8, 20),
            "memory_mb": (150, 400),
            "execution_time": (8, 20),
        },
        "heavy": {
            "cpu": (20, 40),
            "memory_mb": (400, 1000),
            "execution_time": (20, 45),
        },
        "io": {
            "cpu": (4, 12),
            "memory_mb": (300, 700),
            "execution_time": (10, 25),
        },
        "compute": {
            "cpu": (25, 45),
            "memory_mb": (100, 250),
            "execution_time": (15, 35),
        },
    }

    def __init__(self, seed=42):
        self.random = random.Random(seed)
        self.next_request_id = 1

    def generate_request(self, arrival_time):
        request_type = self.random.choices(
            list(self.REQUEST_PROFILES),
            weights=self.REQUEST_WEIGHTS,
            k=1
        )[0]

        profile = self.REQUEST_PROFILES[request_type]

        request = Request(
            request_id=self.next_request_id,
            arrival_time=arrival_time,
            cpu_demand_pct=self.random.uniform(*profile["cpu"]),
            memory_demand_kb=self.random.uniform(
                *profile["memory_mb"]
            ) * 1024,
            execution_time=self.random.uniform(
                *profile["execution_time"]
            ),
            request_type=request_type,
        )

        self.next_request_id += 1

        return request

    def generate_steady(self, duration, arrival_rate):
        return self.generate_piecewise(
            duration,
            [(0, duration, arrival_rate)]
        )

    def generate_spike(
        self,
        duration,
        normal_rate,
        spike_rate,
        spike_start,
        spike_duration
    ):
        spike_end = spike_start + spike_duration

        if spike_start < 0 or spike_end > duration:
            raise ValueError("Spike interval must fit inside duration.")

        return self.generate_piecewise(
            duration,
            [
                (0, spike_start, normal_rate),
                (spike_start, spike_end, spike_rate),
                (spike_end, duration, normal_rate)
            ]
        )

    def generate_burst(
        self,
        duration,
        normal_rate,
        burst_rate,
        burst_start,
        burst_duration
    ):
        burst_end = burst_start + burst_duration

        if burst_start < 0 or burst_end > duration:
            raise ValueError("Burst interval must fit inside duration.")

        return self.generate_piecewise(
            duration,
            [
                (0, burst_start, normal_rate),
                (burst_start, burst_end, burst_rate),
                (burst_end, duration, normal_rate)
            ]
        )

    def generate_piecewise(self, duration, segments):
        requests = []

        for start, end, arrival_rate in segments:
            if arrival_rate <= 0:
                raise ValueError("Arrival rate must be positive.")

            if start < 0 or end > duration or start >= end:
                raise ValueError("Invalid workload segment.")

            current_time = start

            while True:
                current_time += self.random.expovariate(
                    arrival_rate
                )

                if current_time >= end:
                    break

                requests.append(
                    self.generate_request(current_time)
                )

        requests.sort(
            key=lambda request: request.arrival_time
        )

        return requests

    def generate_variable(self, duration, segments):
        return self.generate_piecewise(duration, segments)

    def generate_mixed(self, duration, segments):
        """Several intervals with their own arrival rate in one run."""
        return self.generate_piecewise(duration, segments)
