
from simulation.algorithms.base_algorithms import BaseAlgorithm, break_ties


class ShortestQueue(BaseAlgorithm):
    name = "Shortest Queue"

    def select_server(self, request, servers):
        if not servers:
            return None

        return break_ties(
            servers,
            lambda server: (
                len(server.active_requests)
                + len(server.request_queue)
            )
        )
