
from simulation.runtime_server import RuntimeServer
from simulation.request import Request


historical_state = {
    "cpu_cores": 4,
    "cpu_usage_pct": 60.0,
    "memory_capacity_kb": 1_000_000.0,
    "memory_usage_kb": 400_000.0,
    "memory_usage_pct": 40.0,
    "observation_age_seconds": 0.0,
}

server = RuntimeServer(1194, historical_state)

request1 = Request(
    request_id=1,
    arrival_time=0.0,
    cpu_demand_pct=30.0,
    memory_demand_kb=100_000,
    execution_time=10.0,
    request_type="medium"
)

request2 = Request(
    request_id=2,
    arrival_time=0.0,
    cpu_demand_pct=30.0,
    memory_demand_kb=100_000,
    execution_time=10.0,
    request_type="medium"
)

assert server.start_request(request1, 0.0)
assert server.start_request(request2, 0.0)

print("Allocated CPU:")
print("Request 1:", request1.allocated_cpu_pct)
print("Request 2:", request2.allocated_cpu_pct)

print("Effective CPU:", server.get_effective_cpu_usage())

assert request1.allocated_cpu_pct == 20.0
assert request2.allocated_cpu_pct == 20.0
assert server.get_effective_cpu_usage() == 100.0

server.advance_requests(5.0)

print("\nRemaining work after 5 seconds:")
print("Request 1:", request1.remaining_work)
print("Request 2:", request2.remaining_work)

assert abs(request1.remaining_work - 6.6666667) < 0.0001
assert abs(request2.remaining_work - 6.6666667) < 0.0001
server.advance_requests(15.0)

completed = server.complete_requests(20.0)

print("\nCompleted requests:", len(completed))
print("Final memory usage:", server.get_effective_memory_usage_pct())
print("Active requests:", len(server.active_requests))

assert len(completed) == 2
assert server.get_effective_memory_usage_pct() == 40.0

print("\nAll CPU sharing tests passed.")


print("\nTesting standby server:")

standby = RuntimeServer(
    vm_id=2000,
    standby=True,
    cpu_cores=4,
    cpu_capacity_mhz=10000.0,
    memory_capacity_kb=1_000_000.0
)

assert standby.is_standby
assert not standby.is_active
assert not standby.is_available

assert standby.activate()
assert standby.is_active
assert standby.is_available

assert standby.get_historical_cpu_usage() == 0.0
assert standby.get_historical_memory_usage() == 0.0

assert standby.deactivate()
assert not standby.is_active
assert not standby.is_available

print("All standby server tests passed.")