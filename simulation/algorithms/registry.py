
from .round_robin import RoundRobin
from .least_loaded import LeastLoaded


class AlgorithmRegistry:
    def __init__(self):
        self.algorithms = {}

    def register(self, algorithm_class):
        algorithm_name = algorithm_class.name

        if algorithm_name in self.algorithms:
            raise ValueError(
                f"Algorithm already registered: {algorithm_name}"
            )

        self.algorithms[algorithm_name] = algorithm_class

    def create(self, algorithm_name):
        if algorithm_name not in self.algorithms:
            available = ", ".join(self.algorithms.keys())

            raise ValueError(
                f"Unknown algorithm: {algorithm_name}. "
                f"Available algorithms: {available}"
            )

        return self.algorithms[algorithm_name]()

    def get_available_algorithms(self):
        return list(self.algorithms.keys())


algorithm_registry = AlgorithmRegistry()

algorithm_registry.register(RoundRobin)
algorithm_registry.register(LeastLoaded)
