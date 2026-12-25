
from .base_algorithms import BaseAlgorithm, break_ties


class LeastLoaded(BaseAlgorithm):
    name = "Least Loaded"

    def select_server(self, request, servers):
        if not servers:
            return None

        def score(server):
            return (
                0.5 * server.get_effective_cpu_usage()
                + 0.5 * server.get_effective_memory_usage_pct()
            )

        return break_ties(servers, score)
