
from .round_robin import RoundRobin
from .least_loaded import LeastLoaded
from ai.dqn.scoring_algorithm import ScoringDQNAlgorithm
from .random_selection import RandomSelection
from .weighted_round_robin import WeightedRoundRobin
from .least_connections import LeastConnections
from .weighted_least_connections import WeightedLeastConnections
from .least_cpu import LeastCPU
from .least_memory import LeastMemory
from .locality_greedy import LocalityGreedy
from .power_of_two import PowerOfTwoChoices
from .shortest_queue import ShortestQueue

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

    def create(self, algorithm_name, **kwargs):
        if algorithm_name not in self.algorithms:
            available = ", ".join(self.algorithms.keys())

            raise ValueError(
                f"Unknown algorithm: {algorithm_name}. "
                f"Available algorithms: {available}"
            )

        return self.algorithms[algorithm_name](**kwargs)

    def get_available_algorithms(self):
        return list(self.algorithms.keys())


algorithm_registry = AlgorithmRegistry()

algorithm_registry.register(RoundRobin)
algorithm_registry.register(LeastLoaded)
algorithm_registry.register(ScoringDQNAlgorithm)
algorithm_registry.register(RandomSelection)
algorithm_registry.register(WeightedRoundRobin)
algorithm_registry.register(LeastConnections)
algorithm_registry.register(WeightedLeastConnections)
algorithm_registry.register(ShortestQueue)
algorithm_registry.register(PowerOfTwoChoices)
algorithm_registry.register(LocalityGreedy)
algorithm_registry.register(LeastCPU)
algorithm_registry.register(LeastMemory)