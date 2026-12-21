
from simulation.algorithms.base_algorithms import BaseAlgorithm


class LeastMemory(BaseAlgorithm):
    name = "Least Memory"

    def select_server(self, request, servers):
        if not servers:
            return None

        return min(
            servers,
            key=lambda server: (
                server.get_effective_memory_usage_pct()
                if server.get_effective_memory_usage_pct() is not None
                else float("inf")
            )
        )
