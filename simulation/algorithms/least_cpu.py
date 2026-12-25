
from simulation.algorithms.base_algorithms import BaseAlgorithm, break_ties


class LeastCPU(BaseAlgorithm):
    name = "Least CPU"

    def select_server(self, request, servers):
        if not servers:
            return None

        return break_ties(
            servers,
            lambda server: (
                server.get_effective_cpu_usage()
                if server.get_effective_cpu_usage() is not None
                else float("inf")
            )
        )
