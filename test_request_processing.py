
from simulation.request import Request


request = Request(
    request_id=1,
    arrival_time=0.0,
    cpu_demand_pct=30.0,
    memory_demand_kb=100_000,
    execution_time=10.0,
    request_type="medium"
)

request.start_processing(0.0)

request.allocated_cpu_pct = 15.0

request.advance_processing(5.0)

print("Remaining work after 5 seconds:", request.remaining_work)

assert request.remaining_work == 7.5

request.allocated_cpu_pct = 30.0

request.advance_processing(5.0)

print("Remaining work after another 5 seconds:", request.remaining_work)

assert request.remaining_work == 2.5

request.advance_processing(2.5)

print("Remaining work:", request.remaining_work)

assert request.remaining_work == 0.0

request.complete(12.5)

print("Completion time:", request.completion_time)
print("Response time:", request.response_time)

print("\nAll request processing tests passed.")
