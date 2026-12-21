import copy
import random

from functools import lru_cache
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

STANDBY_SERVER_COUNT = 3

DQN_HISTORICAL_VM_IDS = [
    1, 39, 346, 351, 353, 383, 390, 396, 597, 656,
    660, 772, 846, 908, 980, 984, 997, 998, 1194, 1228
]


@lru_cache(maxsize=1)
def get_historical_loader():
    return HistoricalDataLoader(data_path=DATA_PATH)


@lru_cache(maxsize=1)
def get_predictor():
    return GRUPredictor(
        data_path=DATA_PATH,
        model_path=GRU_MODEL_PATH
    )

def generate_workload(
    scenario,
    duration,
    arrival_rate,
    seed,
    spike_rate=2.5,
    spike_start=3600,
    spike_duration=120,
    burst_rate=2.5,
    burst_start=2400,
    burst_duration=1200
):
    generator = RequestGenerator(seed=seed)

    if scenario == "steady":
        requests = generator.generate_steady(
            duration=duration,
            arrival_rate=arrival_rate
        )

    elif scenario == "spike":
        requests = generator.generate_spike(
            duration=duration,
            normal_rate=arrival_rate,
            spike_rate=spike_rate,
            spike_start=spike_start,
            spike_duration=spike_duration
        )

    elif scenario == "burst":
        requests = generator.generate_burst(
            duration=duration,
            normal_rate=arrival_rate,
            burst_rate=burst_rate,
            burst_start=burst_start,
            burst_duration=burst_duration
        )

    else:
        raise ValueError(
            f"Unsupported workload scenario: {scenario}"
        )

    return requests


def create_algorithm(algorithm_name):
    if algorithm_name == "DQN":
        return algorithm_registry.create(
            "DQN",
            checkpoint_path=DQN_CHECKPOINT_PATH,
            training=False
        )

    return algorithm_registry.create(algorithm_name)


def validate_dqn_server_pool(servers):
    actual_historical_ids = sorted(
        vm_id
        for vm_id, server in servers.items()
        if not server.is_standby
    )

    actual_standby_ids = sorted(
        vm_id
        for vm_id, server in servers.items()
        if server.is_standby
    )

    expected_historical_ids = sorted(DQN_HISTORICAL_VM_IDS)

    if actual_historical_ids != expected_historical_ids:
        missing = sorted(
            set(expected_historical_ids) - set(actual_historical_ids)
        )

        unexpected = sorted(
            set(actual_historical_ids) - set(expected_historical_ids)
        )

        raise ValueError(
            "DQN checkpoint requires the original 20 historical VMs. "
            f"Missing VMs: {missing}. Unexpected VMs: {unexpected}."
        )

    if len(actual_standby_ids) != STANDBY_SERVER_COUNT:
        raise ValueError(
            "DQN requires exactly 3 standby servers. "
            f"Found: {len(actual_standby_ids)}."
        )

    if len(servers) != 23:
        raise ValueError(
            f"DQN requires exactly 23 servers. Found: {len(servers)}."
        )


def run_experiment(
    algorithms,
    scenario="steady",
    duration=7200,
    arrival_rate=0.5,
    seed=42,
    enable_scaling=False,
    scale_out_threshold=25,
    scale_in_threshold=15,
    scaling_cooldown=600,
    spike_rate=2.5,
    spike_start=3600,
    spike_duration=120,
    burst_rate=2.5,
    burst_start=2400,
    burst_duration=1200,
    start_timestamp=None,
    progress_callback=None
):
    if not algorithms:
        raise ValueError("Select at least one algorithm.")

    if duration <= 0:
        raise ValueError("Duration must be positive.")

    if arrival_rate <= 0:
        raise ValueError("Arrival rate must be positive.")

    available_algorithms = algorithm_registry.get_available_algorithms()

    for algorithm_name in algorithms:
        if algorithm_name not in available_algorithms:
            raise ValueError(
                f"Unknown algorithm: {algorithm_name}"
            )

    if "DQN" in algorithms and enable_scaling:
        use_predictor = True
    else:
        use_predictor = "DQN" in algorithms or enable_scaling

    original_requests = generate_workload(
        scenario=scenario,
        duration=duration,
        arrival_rate=arrival_rate,
        seed=seed,
        spike_rate=spike_rate,
        spike_start=spike_start,
        spike_duration=spike_duration,
        burst_rate=burst_rate,
        burst_start=burst_start,
        burst_duration=burst_duration
    )

    if not original_requests:
        raise ValueError(
            "The selected workload generated no requests."
        )

    historical_loader = get_historical_loader()

    predictor = None
    
    if use_predictor:
        predictor = get_predictor()

    results = []
    raw_results = {}

    for algorithm_name in algorithms:
        random.seed(seed)

        algorithm = create_algorithm(algorithm_name)

        requests = copy.deepcopy(original_requests)

        resource_manager = None

        if enable_scaling:
            resource_manager = PredictiveResourceManager(
                predictor=predictor,
                scale_out_threshold=scale_out_threshold,
                scale_in_threshold=scale_in_threshold,
                cooldown_seconds=scaling_cooldown
            )

        include_standby = True

        engine = SimulationEngine(
            historical_loader=historical_loader,
            algorithm=algorithm,
            requests=requests,
            start_timestamp=start_timestamp,
            resource_manager=resource_manager,
            standby_server_count=STANDBY_SERVER_COUNT,
            predictor=predictor,
            include_standby_servers=include_standby,
            progress_callback=(
                lambda value: progress_callback(
                    algorithm_name,
                    "running",
                    value,
                    None
                )
                if progress_callback is not None
                else None
            )
        )

        if algorithm_name == "DQN":
            validate_dqn_server_pool(engine.servers)

        simulation_results = engine.run(
            duration=duration
        )

        metrics = SimulationMetrics.calculate(
            simulation_results
        )

        metrics["scenario"] = scenario
        metrics["algorithm"] = algorithm_name
        metrics["total_requests"] = simulation_results["total_requests"]
        metrics["completed_requests"] = simulation_results["completed_count"]
        metrics["rejected_requests"] = simulation_results["rejected_count"]
        metrics["pending_requests"] = simulation_results["pending_count"]

        results.append(metrics)

        if progress_callback is not None:
            progress_callback(
                algorithm_name,
                "completed",
                1.0,
                metrics
            )
            
        raw_results[algorithm_name] = simulation_results

    return {
        "scenario": scenario,
        "duration": duration,
        "seed": seed,
        "total_requests": len(original_requests),
        "algorithms": list(algorithms),
        "scaling_enabled": enable_scaling,
        "metrics": results,
        "raw_results": raw_results
    }