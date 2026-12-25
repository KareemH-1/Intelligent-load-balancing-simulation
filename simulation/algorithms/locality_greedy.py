"""Pick the machine that will finish soonest for this request class."""

from simulation.algorithms.base_algorithms import BaseAlgorithm, break_ties


class LocalityGreedy(BaseAlgorithm):
    name = "Locality Greedy"

    def select_server(self, request, servers):
        if not servers:
            return None

        def score(server):
            waiting = len(server.active_requests) + len(server.request_queue)

            rate = 1.0

            if server.locality is not None:
                rate = server.locality.speed(
                    server.vm_id, request.request_type, None
                )

            return (waiting + 1.0) / rate

        return break_ties(servers, score, None)
