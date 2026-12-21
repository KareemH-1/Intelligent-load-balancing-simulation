
from simulation.algorithms.base_algorithms import BaseAlgorithm


class WeightedRoundRobin(BaseAlgorithm):
    name = "Weighted Round Robin"

    def __init__(self):
        self.current_weights = {}

    def select_server(self, request, servers):
        if not servers:
            return None

        total_weight = 0
        selected_server = None
        highest_weight = None

        active_server_ids = {
            server.vm_id for server in servers
        }

        self.current_weights = {
            vm_id: weight
            for vm_id, weight in self.current_weights.items()
            if vm_id in active_server_ids
        }

        for server in servers:
            weight = server.historical_state["cpu_capacity_mhz"]

            if weight <= 0:
                raise ValueError(
                    f"Server {server.vm_id} has invalid CPU capacity."
                )

            if server.vm_id not in self.current_weights:
                self.current_weights[server.vm_id] = 0

            self.current_weights[server.vm_id] += weight
            total_weight += weight

            if (
                highest_weight is None
                or self.current_weights[server.vm_id] > highest_weight
            ):
                highest_weight = self.current_weights[server.vm_id]
                selected_server = server

        self.current_weights[selected_server.vm_id] -= total_weight

        return selected_server
