
from simulation.algorithms.base_algorithms import BaseAlgorithm, break_ties


class LeastMemory(BaseAlgorithm):
    name = "Least Memory"

    def select_server(self, request, servers):
        if not servers:
            return None

        return break_ties(
            servers,
            lambda server: (
                server.get_effective_memory_usage_pct()
                if server.get_effective_memory_usage_pct() is not None
                else float("inf")
            )
        )
