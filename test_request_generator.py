
from simulation.request_generator import RequestGenerator


generator = RequestGenerator(seed=42)

requests = generator.generate_steady(
    duration=300,
    arrival_rate=0.5
)

print("Total requests:", len(requests))

print("\nFirst 10 requests:")

for request in requests[:10]:
    print(
        f"ID={request.request_id} | "
        f"Arrival={request.arrival_time:.2f}s | "
        f"Type={request.request_type} | "
        f"CPU={request.cpu_demand_pct:.2f}% | "
        f"Memory={request.memory_demand_kb / 1024:.2f} MB | "
        f"Duration={request.execution_time:.2f}s"
    )

print("\nRequest type distribution:")

for request_type in ["light", "medium", "heavy"]:
    count = sum(
        request.request_type == request_type
        for request in requests
    )

    print(f"{request_type}: {count}")
