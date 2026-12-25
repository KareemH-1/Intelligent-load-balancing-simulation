
from simulation.algorithms.base_algorithms import BaseAlgorithm, break_ties


class LeastConnections(BaseAlgorithm):
    name = "Least Connections"

    def select_server(self, request, servers):
        if not servers:
            return None

        return break_ties(
            servers,
            lambda server: len(server.active_requests)
        )
