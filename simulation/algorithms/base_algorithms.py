class BaseAlgorithm:
    name = "Base Algorithm"

    # Only algorithms that declare this receive the GRU forecast. Every other
    # algorithm is a baseline and must never see it.
    uses_forecast = False

    def on_simulation_start(
        self,
        servers,
        predictor=None,
        start_timestamp=None
    ):
        pass

    def select_server(self, request, servers):
        raise NotImplementedError(
            "Each load balancing algorithm must implement select_server()."
        )

    def on_request_completed(self, request):
        pass

    def on_simulation_end(self):
        pass


def break_ties(servers, score, timestamp=None):
    """Pick the least busy of the servers that share the best score.

    min() over equal scores always returned the first server in the list, so
    every idle server looked interchangeable and the first one took all the
    traffic. The tie-break uses the live load ledger: in-flight work, queued
    work and how much has been assigned recently.
    """
    if not servers:
        return None

    best_score = min(score(server) for server in servers)

    tied = [
        server
        for server in servers
        if score(server) <= best_score + 1e-9
    ]

    return min(
        tied,
        key=lambda server: (
            server.get_load_score(timestamp),
            server.assigned_requests,
            server.vm_id
        )
    )
