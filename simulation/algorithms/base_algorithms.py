
class BaseAlgorithm:
    name = "Base Algorithm"

    def select_server(self, request, servers):
        raise NotImplementedError(
            "Each load balancing algorithm must implement select_server()."
        )
