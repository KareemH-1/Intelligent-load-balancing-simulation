
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.request_generator import RequestGenerator
from simulation.simulation_engine import SimulationEngine
from simulation.algorithms import algorithm_registry

from simulation.metrics import SimulationMetrics

# Load historical server data
loader = HistoricalDataLoader()

# Generate incoming requests
generator = RequestGenerator(seed=42)

requests = generator.generate_steady(
    duration=300,
    arrival_rate=0.5
)

# Select algorithm through the registry
algorithm = algorithm_registry.create("Round Robin")

# Create simulation
engine = SimulationEngine(
    historical_loader=loader,
    algorithm=algorithm,
    requests=requests
)

# Run simulation
results = engine.run(duration=300)
metrics = SimulationMetrics.calculate(results)

# Display results
print("=" * 50)
print("SIMULATION RESULTS")
print("=" * 50)

print("Algorithm:", results["algorithm"])
print("Duration:", results["duration"], "seconds")
print("Total requests:", results["total_requests"])
print("Completed:", results["completed_count"])
print("Rejected:", results["rejected_count"])
print("Pending:", results["pending_count"])
print("Throughput:", round(results["throughput"], 3), "requests/sec")

print("\nSERVER RESULTS")
print("-" * 50)

for vm_id, state in results["server_states"].items():
    print(
        f"VM {vm_id} | "
        f"Completed: {state['completed_requests']} | "
        f"Active: {state['active_requests']} | "
        f"Queued: {state['queued_requests']} | "
        f"CPU: {state['effective_cpu_pct']:.2f}% | "
        f"Memory: {state['effective_memory_pct']:.2f}%"
    )

print("\nAll simulation engine tests completed.")


second_engine = SimulationEngine(
    historical_loader=loader,
    algorithm=algorithm_registry.create("Round Robin"),
    requests=requests
)

second_results = second_engine.run(duration=300)

assert (
    results["completed_count"]
    == second_results["completed_count"]
)

assert (
    results["rejected_count"]
    == second_results["rejected_count"]
)

assert (
    results["pending_count"]
    == second_results["pending_count"]
)

print("\nRepeatability test passed.")



print("=" * 50)
print("=" * 50)

print("\nPERFORMANCE METRICS")
print("-" * 50)

print(
    "Average response time:",
    round(metrics["average_response_time"], 2),
    "seconds"
)

print(
    "P95 response time:",
    round(metrics["p95_response_time"], 2),
    "seconds"
)

print(
    "Average waiting time:",
    round(metrics["average_waiting_time"], 2),
    "seconds"
)

print(
    "Completion rate:",
    round(metrics["completion_rate_pct"], 2),
    "%"
)

print(
    "Rejection rate:",
    round(metrics["rejection_rate_pct"], 2),
    "%"
)

print(
    "Completion distribution (standard deviation):",
    round(metrics["completion_std_dev"], 2)
)

print(
    "Average final CPU:",
    round(metrics["average_final_cpu_pct"], 2),
    "%"
)

print(
    "Average final memory:",
    round(metrics["average_final_memory_pct"], 2),
    "%"
)