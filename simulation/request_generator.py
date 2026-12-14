
import random

from simulation.request import Request


class RequestGenerator:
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
    }

    def __init__(self, seed=42):
        self.random = random.Random(seed)
        self.next_request_id = 1

    def generate_request(self, arrival_time):
        request_type = self.random.choices(
            ["light", "medium", "heavy"],
            weights=[0.50, 0.35, 0.15],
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
        requests = []
        current_time = 0.0

        while True:
            current_time += self.random.expovariate(arrival_rate)

            if current_time >= duration:
                break

            requests.append(self.generate_request(current_time))

        return requests

    def generate_burst(
        self,
        duration,
        normal_rate,
        burst_rate,
        burst_start,
        burst_duration
    ):
        requests = []
        current_time = 0.0
        burst_end = burst_start + burst_duration

        while True:
            if current_time < burst_start:
                rate = normal_rate
            elif current_time < burst_end:
                rate = burst_rate
            else:
                rate = normal_rate

            current_time += self.random.expovariate(rate)

            if current_time >= duration:
                break

            requests.append(self.generate_request(current_time))

        return requests

    def generate_variable(self, duration, segments):
        requests = []

        for start, end, arrival_rate in segments:
            current_time = start

            while True:
                current_time += self.random.expovariate(arrival_rate)

                if current_time >= end or current_time >= duration:
                    break

                requests.append(
                    self.generate_request(current_time)
                )

        requests.sort(key=lambda request: request.arrival_time)

        return requests
