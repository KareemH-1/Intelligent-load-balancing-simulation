
from simulation.algorithms.base_algorithms import BaseAlgorithm


class WeightedLeastConnections(BaseAlgorithm):
    name = "Weighted Least Connections"

    def select_server(self, request, servers):
        if not servers:
            return None

        selected_server = None
        lowest_score = None

        for server in servers:
            cpu_capacity = server.historical_state["cpu_capacity_mhz"]

            if cpu_capacity <= 0:
                continue

            score = len(server.active_requests) / cpu_capacity

            if lowest_score is None or score < lowest_score:
                lowest_score = score
                selected_server = server

        return selected_server
