
import random

from simulation.algorithms.base_algorithms import BaseAlgorithm


class RandomSelection(BaseAlgorithm):
    name = "Random"

    def select_server(self, request, servers):
        if not servers:
            return None

        return random.choice(servers)
