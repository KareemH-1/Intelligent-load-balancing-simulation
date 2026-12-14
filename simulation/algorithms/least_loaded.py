
from .base_algorithms import BaseAlgorithm


class LeastLoaded(BaseAlgorithm):
    name = "Least Loaded"

    def select_server(self, request, servers):
        if not servers:
            return None

        best_server = None
        lowest_score = float("inf")

        for server in servers:
            if not server.is_available:
                continue

            cpu_usage = server.get_effective_cpu_usage()
            memory_usage = server.get_effective_memory_usage_pct()

            score = (
                0.5 * cpu_usage
                + 0.5 * memory_usage
            )

            if score < lowest_score:
                lowest_score = score
                best_server = server

        return best_server
