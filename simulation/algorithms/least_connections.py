
from simulation.algorithms.base_algorithms import BaseAlgorithm


class LeastConnections(BaseAlgorithm):
    name = "Least Connections"

    def select_server(self, request, servers):
        if not servers:
            return None

        return min(
            servers,
            key=lambda server: len(server.active_requests)
        )
