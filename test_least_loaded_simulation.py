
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
algorithm = algorithm_registry.create("Least Loaded")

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


# Repeatability test: run Least Loaded again with fresh requests

repeatability_generator = RequestGenerator(seed=42)

repeatability_requests = repeatability_generator.generate_steady(
    duration=300,
    arrival_rate=0.5
)

repeatability_engine = SimulationEngine(
    historical_loader=loader,
    algorithm=algorithm_registry.create("Least Loaded"),
    requests=repeatability_requests
)

repeatability_results = repeatability_engine.run(duration=300)

assert (
    results["completed_count"]
    == repeatability_results["completed_count"]
)

assert (
    results["rejected_count"]
    == repeatability_results["rejected_count"]
)

assert (
    results["pending_count"]
    == repeatability_results["pending_count"]
)

print("\nLeast Loaded repeatability test passed.")


# Fair comparison: Round Robin with a fresh copy of the same workload

comparison_generator = RequestGenerator(seed=42)

comparison_requests = comparison_generator.generate_steady(
    duration=300,
    arrival_rate=0.5
)

comparison_engine = SimulationEngine(
    historical_loader=loader,
    algorithm=algorithm_registry.create("Round Robin"),
    requests=comparison_requests
)

comparison_results = comparison_engine.run(duration=300)

comparison_metrics = SimulationMetrics.calculate(comparison_results)

print("\nALGORITHM COMPARISON")
print("-" * 50)

print(
    f"{'Metric':<25}"
    f"{'Least Loaded':<15}"
    f"{'Round Robin':<15}"
)

print("-" * 50)

print(
    f"{'Completed':<25}"
    f"{results['completed_count']:<15}"
    f"{comparison_results['completed_count']:<15}"
)

print(
    f"{'Rejected':<25}"
    f"{results['rejected_count']:<15}"
    f"{comparison_results['rejected_count']:<15}"
)

print(
    f"{'Pending':<25}"
    f"{results['pending_count']:<15}"
    f"{comparison_results['pending_count']:<15}"
)

print(
    f"{'Throughput':<25}"
    f"{results['throughput']:<15.3f}"
    f"{comparison_results['throughput']:<15.3f}"
)

print(
    f"{'Avg Response Time':<25}"
    f"{metrics['average_response_time']:<15.2f}"
    f"{comparison_metrics['average_response_time']:<15.2f}"
)

print(
    f"{'P95 Response Time':<25}"
    f"{metrics['p95_response_time']:<15.2f}"
    f"{comparison_metrics['p95_response_time']:<15.2f}"
)

print("\nBoth simulations used the same workload and independent request objects.")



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