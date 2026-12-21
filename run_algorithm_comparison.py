
import copy
import csv
import random
from pathlib import Path

from simulation.historical_data_loader import HistoricalDataLoader
from simulation.request_generator import RequestGenerator
from simulation.predictive_resource_manager import PredictiveResourceManager
from simulation.simulation_engine import SimulationEngine
from simulation.algorithms.registry import algorithm_registry
from simulation.metrics import SimulationMetrics
from ai.forecasting.predictor import GRUPredictor


DATA_PATH = "Data/historical_server_resources.csv"
GRU_MODEL_PATH = "models/gru_forecaster.pth"
DQN_CHECKPOINT_PATH = "models/dqn_checkpoint.pth"

DURATION = 7200
ARRIVAL_RATE = 0.5
REQUEST_SEED = 42

SPIKE_RATE = 2.5
SPIKE_START = 3600
SPIKE_DURATION = 120

BURST_RATE = 2.5
BURST_START = 2400
BURST_DURATION = 1200

SCALE_OUT_THRESHOLD = 25
SCALE_IN_THRESHOLD = 15
SCALING_COOLDOWN = 600

STANDBY_SERVER_COUNT = 3

OUTPUT_DIRECTORY = Path("results")

ALGORITHMS = [
    "Round Robin",
    "Weighted Round Robin",
    "Random",
    "Least Connections",
    "Weighted Least Connections",
    "Least Loaded",
    "Least CPU",
    "Least Memory",
    "Power of Two Choices",
    "Shortest Queue",
    "DQN"
]


def generate_workloads():
    workloads = {}

    print("\nGENERATING STEADY WORKLOAD")

    generator = RequestGenerator(seed=REQUEST_SEED)

    workloads["steady"] = generator.generate_steady(
        duration=DURATION,
        arrival_rate=ARRIVAL_RATE
    )

    print(
        f"Steady requests: {len(workloads['steady'])}"
    )

    print("\nGENERATING SPIKE WORKLOAD")

    generator = RequestGenerator(seed=REQUEST_SEED)

    workloads["spike"] = generator.generate_spike(
        duration=DURATION,
        normal_rate=ARRIVAL_RATE,
        spike_rate=SPIKE_RATE,
        spike_start=SPIKE_START,
        spike_duration=SPIKE_DURATION
    )

    print(
        f"Spike requests: {len(workloads['spike'])}"
    )

    print("\nGENERATING BURST WORKLOAD")

    generator = RequestGenerator(seed=REQUEST_SEED)

    workloads["burst"] = generator.generate_burst(
        duration=DURATION,
        normal_rate=ARRIVAL_RATE,
        burst_rate=BURST_RATE,
        burst_start=BURST_START,
        burst_duration=BURST_DURATION
    )

    print(
        f"Burst requests: {len(workloads['burst'])}"
    )

    return workloads


def create_algorithm(algorithm_name):
    if algorithm_name == "DQN":
        return algorithm_registry.create(
            "DQN",
            checkpoint_path=DQN_CHECKPOINT_PATH,
            training=False
        )

    return algorithm_registry.create(algorithm_name)


def run_algorithm(
    scenario_name,
    algorithm_name,
    original_requests
):
    print(f"\nRunning: {algorithm_name}")

    random.seed(REQUEST_SEED)

    historical_loader = HistoricalDataLoader(
        data_path=DATA_PATH
    )

    predictor = GRUPredictor(
        data_path=DATA_PATH,
        model_path=GRU_MODEL_PATH
    )

    resource_manager = PredictiveResourceManager(
        predictor=predictor,
        scale_out_threshold=SCALE_OUT_THRESHOLD,
        scale_in_threshold=SCALE_IN_THRESHOLD,
        cooldown_seconds=SCALING_COOLDOWN
    )

    algorithm = create_algorithm(algorithm_name)

    requests = copy.deepcopy(original_requests)

    engine = SimulationEngine(
        historical_loader=historical_loader,
        algorithm=algorithm,
        requests=requests,
        resource_manager=resource_manager,
        standby_server_count=STANDBY_SERVER_COUNT
    )

    results = engine.run(duration=DURATION)

    metrics = SimulationMetrics.calculate(results)

    metrics["scenario"] = scenario_name
    metrics["algorithm"] = algorithm_name
    metrics["total_requests"] = results["total_requests"]
    metrics["completed_requests"] = results["completed_count"]
    metrics["rejected_requests"] = results["rejected_count"]
    metrics["pending_requests"] = results["pending_count"]

    print(
        f"Completed: {metrics['completed_requests']}"
        f" / {metrics['total_requests']}"
    )

    print(
        f"Throughput: {metrics['throughput']:.4f}"
    )

    print(
        f"Average response time: "
        f"{metrics['average_response_time']:.4f}"
    )

    print(
        f"Completion rate: "
        f"{metrics['completion_rate_pct']:.2f}%"
    )

    return metrics


def save_results(results, output_path):
    if not results:
        return

    fieldnames = list(results[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"Results saved to: {output_path}")


def main():
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    workloads = generate_workloads()

    all_results = []

    for scenario_name, requests in workloads.items():
        print("\n" + "=" * 60)
        print(f"SCENARIO: {scenario_name.upper()}")
        print(f"Total requests: {len(requests)}")
        print("=" * 60)

        scenario_results = []

        for algorithm_name in ALGORITHMS:
            metrics = run_algorithm(
                scenario_name,
                algorithm_name,
                requests
            )

            scenario_results.append(metrics)
            all_results.append(metrics)

        output_path = (
            OUTPUT_DIRECTORY
            / f"{scenario_name}_comparison.csv"
        )

        save_results(
            scenario_results,
            output_path
        )

        print(
            f"\n{scenario_name.upper()} "
            "COMPARISON COMPLETED"
        )

    save_results(
        all_results,
        OUTPUT_DIRECTORY / "all_scenarios_comparison.csv"
    )

    print("\nALL 33 SIMULATIONS COMPLETED")


if __name__ == "__main__":
    main()
