
from .base_algorithms import BaseAlgorithm


class RoundRobin(BaseAlgorithm):
    name = "Round Robin"

    def __init__(self):
        self.current_index = 0

    def select_server(self, request, servers):
        if not servers:
            return None

        server_count = len(servers)

        for _ in range(server_count):
            server = servers[self.current_index % server_count]

            self.current_index = (
                self.current_index + 1
            ) % server_count

            if server.is_available:
                return server

        return None
