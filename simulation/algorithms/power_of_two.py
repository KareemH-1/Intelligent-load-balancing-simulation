
import random

from simulation.algorithms.base_algorithms import BaseAlgorithm


class PowerOfTwoChoices(BaseAlgorithm):
    name = "Power of Two Choices"

    def select_server(self, request, servers):
        if not servers:
            return None

        if len(servers) == 1:
            return servers[0]

        candidates = random.sample(servers, 2)

        def calculate_load(server):
            cpu = server.get_effective_cpu_usage()
            memory = server.get_effective_memory_usage_pct()

            if cpu is None or memory is None:
                return float("inf")

            return (cpu + memory) / 2

        return min(candidates, key=calculate_load)
