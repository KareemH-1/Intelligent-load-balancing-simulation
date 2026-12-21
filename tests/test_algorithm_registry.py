
from types import SimpleNamespace

from simulation.algorithms import algorithm_registry


print("Available algorithms:")
print(algorithm_registry.get_available_algorithms())

algorithm = algorithm_registry.create("Round Robin")

servers = [
    SimpleNamespace(vm_id=1, is_available=True),
    SimpleNamespace(vm_id=2, is_available=False),
    SimpleNamespace(vm_id=3, is_available=True),
]

selected_servers = []

for _ in range(4):
    server = algorithm.select_server(None, servers)
    selected_servers.append(server.vm_id)

print("\nSelected servers:")
print(selected_servers)

assert selected_servers == [1, 3, 1, 3]

print("\nAll algorithm registry tests passed.")
