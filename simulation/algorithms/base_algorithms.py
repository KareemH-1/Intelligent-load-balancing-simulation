class BaseAlgorithm:
    name = "Base Algorithm"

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