import copy
import hashlib
import json
import math
import random

from functools import lru_cache
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.request_generator import RequestGenerator
from simulation.capacity_controller import (
    LearnedCapacityManager,
    ReactiveCapacityManager
)
from simulation.predictive_resource_manager import PredictiveResourceManager
from simulation.simulation_engine import SimulationEngine
from simulation.algorithms.registry import algorithm_registry
from simulation.metrics import SimulationMetrics
from ai.forecasting.predictor import GRUPredictor


DATA_PATH = "Data/historical_server_resources.csv"
GRU_MODEL_PATH = "models/gru_forecaster.pth"
# The shipped policy. It requires a router that honours the candidate list.
DQN_CHECKPOINT_PATH = "models/router_lat.pth"

# Sampling temperature, selected on the validation seed. See the README.
DQN_TEMPERATURE = 0.0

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

def build_segments(
    scenario,
    duration,
    arrival_rate,
    spike_rate=2.5,
    spike_start=3600,
    spike_duration=120,
    burst_rate=2.5,
    burst_start=2400,
    burst_duration=1200,
    segments=None,
    period_seconds=None,
    amplitude=None,
    network_delay=0.0,
    capacity_min=1.0,
    capacity_max=1.0,
    locality_enabled=False,
    locality_gain=0.30,
    locality_cross_decay=0.10,
    locality_decay_per_second=1.0 / 900.0,
    locality_max_speedup=2.0
):
    """Every workload shape becomes a list of (start, end, rate) intervals."""
    if scenario == "mixed":
        if not segments:
            raise ValueError(
                "A mixed workload needs at least one interval."
            )

        cleaned = []

        for start, end, rate in segments:
            start = float(start)
            end = float(end)
            rate = float(rate)

            if start < 0 or end > duration or start >= end:
                raise ValueError(
                    "Every interval must fit inside the run duration."
                )

            if rate <= 0:
                raise ValueError("Arrival rates must be positive.")

            cleaned.append((start, end, rate))

        return cleaned

    if scenario == "steady":
        return [(0.0, float(duration), float(arrival_rate))]

    if scenario == "ramp":
        # Linear rise to the peak over the first half, linear fall over the
        # second. Twelve slices so the rate keeps moving.
        slices = 12
        step = float(duration) / slices
        segments = []

        for index in range(slices):
            position = (index + 0.5) / slices
            peak_factor = float(burst_rate) / float(arrival_rate)

            factor = 1.0 + (peak_factor - 1.0) * (
                2 * position if position <= 0.5 else 2 * (1 - position)
            )

            segments.append((
                index * step,
                (index + 1) * step,
                float(arrival_rate) * factor
            ))

        return segments

    if scenario == "steps":
        # Four steps: low, medium, high, low.
        step = float(duration) / 4

        rates = [
            float(arrival_rate),
            float(arrival_rate) * 1.8,
            float(burst_rate),
            float(arrival_rate) * 0.6
        ]

        return [
            (index * step, (index + 1) * step, rate)
            for index, rate in enumerate(rates)
        ]

    if scenario == "periodic":
        # A cycle with bursts on top.
        slices = 60
        step = float(duration) / slices
        period = float(period_seconds) if period_seconds else float(duration)
        amplitude = float(amplitude) if amplitude is not None else 0.8

        segments = []

        for index in range(slices):
            start = index * step
            end = (index + 1) * step
            middle = (start + end) / 2

            wave = math.sin(2 * math.pi * middle / period)

            rate = float(arrival_rate) * (1.0 + amplitude * wave)

            # Two bursts on top of the cycle.
            for burst_at in (0.35, 0.7):
                burst_start = duration * burst_at
                if burst_start <= middle < burst_start + duration * 0.08:
                    rate += float(burst_rate)

            segments.append((start, end, max(0.05, rate)))

        return segments

    if scenario == "saturation":
        # Rates past what the pool can absorb.
        step = float(duration) / 4

        rates = [2.0, 6.0, 10.0, 3.0]

        return [
            (index * step, (index + 1) * step, rate)
            for index, rate in enumerate(rates)
        ]

    if scenario == "multiburst":
        # Three bursts at different points, each shorter than the last gap.
        segments = []
        cursor = 0.0
        positions = [0.15, 0.45, 0.75]
        length = max(60.0, float(duration) * 0.10)

        for position in positions:
            start = float(duration) * position
            end = min(start + length, float(duration))

            if start > cursor:
                segments.append((cursor, start, float(arrival_rate)))

            segments.append((start, end, float(burst_rate)))
            cursor = end

        if cursor < float(duration):
            segments.append((cursor, float(duration), float(arrival_rate)))

        return segments

    if scenario == "wave":
        # Continuously varying rate, 24 slices, never flat.
        slices = 24
        step = float(duration) / slices
        segments = []

        for index in range(slices):
            position = (index + 0.5) / slices
            peak_factor = float(burst_rate) / float(arrival_rate)

            factor = 1.0 + (peak_factor - 1.0) * (
                0.5 - 0.5 * math.cos(2 * math.pi * position)
            )

            segments.append((
                index * step,
                (index + 1) * step,
                float(arrival_rate) * factor
            ))

        return segments

    if scenario == "spike":
        spike_end = spike_start + spike_duration

        if spike_start < 0 or spike_end > duration:
            raise ValueError("Spike interval must fit inside duration.")

        return [
            (0.0, float(spike_start), float(arrival_rate)),
            (float(spike_start), float(spike_end), float(spike_rate)),
            (float(spike_end), float(duration), float(arrival_rate))
        ]

    if scenario == "burst":
        burst_end = burst_start + burst_duration

        if burst_start < 0 or burst_end > duration:
            raise ValueError("Burst interval must fit inside duration.")

        return [
            (0.0, float(burst_start), float(arrival_rate)),
            (float(burst_start), float(burst_end), float(burst_rate)),
            (float(burst_end), float(duration), float(arrival_rate))
        ]

    raise ValueError(f"Unsupported workload scenario: {scenario}")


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
    burst_duration=1200,
    segments=None,
    target_request_count=None,
    period_seconds=None,
    amplitude=None,
    network_delay=0.0,
    capacity_min=1.0,
    capacity_max=1.0,
    locality_enabled=False,
    locality_gain=0.30,
    locality_cross_decay=0.10,
    locality_decay_per_second=1.0 / 900.0,
    locality_max_speedup=2.0
):
    segments = build_segments(
        scenario=scenario,
        duration=duration,
        arrival_rate=arrival_rate,
        spike_rate=spike_rate,
        spike_start=spike_start,
        spike_duration=spike_duration,
        burst_rate=burst_rate,
        burst_start=burst_start,
        burst_duration=burst_duration,
        segments=segments,
        period_seconds=period_seconds,
        amplitude=amplitude
    )

    def build(scale):
        generator = RequestGenerator(seed=seed)

        return generator.generate_variable(
            duration,
            [
                (start, end, rate * scale)
                for start, end, rate in segments
            ]
        )

    requests = build(1.0)

    if target_request_count:
        if target_request_count <= 0:
            raise ValueError("Request count must be positive.")

        if requests:
            requests = build(
                float(target_request_count) / len(requests)
            )

    return requests


def mean_rate(segments, duration):
    total = sum(
        (end - start) * rate for start, end, rate in segments
    )

    return total / duration if duration else 0.0


def change_points(segments, ratio=1.5):
    """Times where the arrival rate crosses 1.5x the run's average rate.

    Works for abrupt steps and for smooth ramps: the crossings are the moments
    the workload goes from ordinary to heavy and back again.
    """
    if not segments:
        return []

    duration = segments[-1][1] - segments[0][0]
    average = mean_rate(segments, duration)

    if average <= 0:
        return []

    threshold = average * ratio

    points = []
    was_high = segments[0][2] >= threshold

    for start, end, rate in segments[1:]:
        is_high = rate >= threshold

        if is_high != was_high:
            points.append(start)
            was_high = is_high

    return points


def phase_definitions(segments, duration):
    """Pre-change, the change, and after it, for every change point."""
    points = change_points(segments)

    boundaries = [0.0] + points + [float(duration)]

    phases = []

    for index in range(len(boundaries) - 1):
        start = boundaries[index]
        end = boundaries[index + 1]

        if end <= start:
            continue

        rate = 0.0

        for segment_start, segment_end, segment_rate in segments:
            overlap = min(end, segment_end) - max(start, segment_start)

            if overlap > 0:
                rate += overlap * segment_rate

        phases.append({
            "label": f"phase {index + 1}",
            "start": start,
            "end": end,
            "mean_rate": rate / (end - start)
        })

    return phases


def window_definitions(segments, duration, before=120.0, after=300.0):
    """Windows around every change point, plus one per phase."""
    windows = []

    for index, point in enumerate(change_points(segments)):
        windows.append({
            "label": f"change {index + 1} before",
            "start": max(0.0, point - before),
            "end": point
        })

        windows.append({
            "label": f"change {index + 1} after",
            "start": point,
            "end": min(float(duration), point + after)
        })

    return windows


def run_matrix(
    algorithms,
    settings,
    progress_callback=None
):
    """Every algorithm with predictive scaling off and on."""
    results = {}

    for scaling in (False, True):
        experiment = run_experiment(
            algorithms=algorithms,
            enable_scaling=scaling,
            progress_callback=progress_callback,
            **settings
        )

        for metrics in experiment["metrics"]:
            results[(metrics["algorithm"], scaling)] = metrics

    return results


def create_algorithm(algorithm_name, checkpoint_path=None,
                     temperature=None):
    if algorithm_name == "DQN":
        algorithm = algorithm_registry.create(
            "DQN",
            checkpoint_path=checkpoint_path or DQN_CHECKPOINT_PATH,
            training=False
        )

        algorithm.temperature = float(
            DQN_TEMPERATURE if temperature is None else temperature
        )

        return algorithm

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

    if not actual_standby_ids:
        raise ValueError(
            "DQN requires standby servers. "
            f"Found: {len(actual_standby_ids)}."
        )

    expected_total = len(expected_historical_ids) + len(actual_standby_ids)

    if len(servers) != expected_total:
        raise ValueError(
            f"DQN requires {expected_total} servers. Found: {len(servers)}."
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
    progress_callback=None,
    segments=None,
    target_request_count=None,
    scaling_interval=60,
    placement_cap=2.0,
    standby_server_count=STANDBY_SERVER_COUNT,
    dqn_checkpoint=None,
    dqn_temperature=None,
    capacity_controller="threshold",
    capacity_checkpoint="models/capacity_dqn.pth",
    cold_start_seconds=300.0,
    cold_start_fraction=0.3,
    period_seconds=None,
    amplitude=None,
    network_delay=0.0,
    capacity_min=1.0,
    capacity_max=1.0,
    locality_enabled=False,
    locality_gain=0.30,
    locality_cross_decay=0.10,
    locality_decay_per_second=1.0 / 900.0,
    locality_max_speedup=2.0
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

    workload_segments = build_segments(
        scenario=scenario,
        duration=duration,
        arrival_rate=arrival_rate,
        spike_rate=spike_rate,
        spike_start=spike_start,
        spike_duration=spike_duration,
        burst_rate=burst_rate,
        burst_start=burst_start,
        burst_duration=burst_duration,
        segments=segments,
        period_seconds=period_seconds,
        amplitude=amplitude
    )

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
        burst_duration=burst_duration,
        segments=segments,
        target_request_count=target_request_count,
        period_seconds=period_seconds,
        amplitude=amplitude
    )

    workload = {
        "segments": workload_segments,
        "network_delay": network_delay,
        "capacity_min": capacity_min,
        "capacity_max": capacity_max,
        "locality": locality_enabled,
        "change_points": change_points(workload_segments),
        "burst_start": burst_start if scenario in ("burst", "mixed") else None,
        "burst_end": (
            burst_start + burst_duration
            if scenario == "burst" else None
        )
    }

    if scenario == "mixed":
        busiest = max(workload_segments, key=lambda item: item[2])
        workload["burst_start"] = busiest[0]
        workload["burst_end"] = busiest[1]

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

        algorithm = create_algorithm(
            algorithm_name, dqn_checkpoint, dqn_temperature
        )

        requests = copy.deepcopy(original_requests)

        resource_manager = None

        if enable_scaling:
            if capacity_controller == "learned":
                resource_manager = LearnedCapacityManager(
                    predictor=predictor,
                    checkpoint_path=capacity_checkpoint,
                    training=False,
                    scale_out_threshold=scale_out_threshold,
                    scale_in_threshold=scale_in_threshold,
                    cooldown_seconds=scaling_cooldown
                )
            elif capacity_controller == "reactive":
                resource_manager = ReactiveCapacityManager(
                    predictor=predictor,
                    scale_out_threshold=scale_out_threshold,
                    scale_in_threshold=scale_in_threshold,
                    cooldown_seconds=scaling_cooldown
                )
            else:
                resource_manager = PredictiveResourceManager(
                    predictor=predictor,
                    scale_out_threshold=scale_out_threshold,
                    scale_in_threshold=scale_in_threshold,
                    cooldown_seconds=scaling_cooldown
                )

            if hasattr(resource_manager, "total_requests"):
                resource_manager.total_requests = len(requests)

        include_standby = True

        engine = SimulationEngine(
            historical_loader=historical_loader,
            algorithm=algorithm,
            requests=requests,
            start_timestamp=start_timestamp,
            resource_manager=resource_manager,
            standby_server_count=standby_server_count,
            predictor=predictor,
            include_standby_servers=include_standby,
            scaling_interval=scaling_interval,
            placement_cap=placement_cap,
            cold_start_seconds=cold_start_seconds,
            cold_start_fraction=cold_start_fraction,
            network_delay=network_delay,
            capacity_min=capacity_min,
            capacity_max=capacity_max,
            locality_enabled=locality_enabled,
            locality_gain=locality_gain,
            locality_cross_decay=locality_cross_decay,
            locality_decay_per_second=locality_decay_per_second,
            locality_max_speedup=locality_max_speedup,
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
            simulation_results,
            workload=workload
        )

        phase_rows = SimulationMetrics.window_metrics(
            simulation_results,
            phase_definitions(workload_segments, duration)
        )

        window_rows = SimulationMetrics.window_metrics(
            simulation_results,
            window_definitions(workload_segments, duration)
        )

        metrics["scenario"] = scenario
        metrics["algorithm"] = algorithm_name
        metrics["total_requests"] = simulation_results["total_requests"]
        metrics["completed_requests"] = simulation_results["completed_count"]
        metrics["rejected_requests"] = simulation_results["rejected_count"]
        metrics["pending_requests"] = simulation_results["pending_count"]
        metrics["switch_count"] = getattr(algorithm, "switch_count", None)
        metrics["decisions"] = getattr(algorithm, "decisions", None)

        results.append(metrics)

        if progress_callback is not None:
            progress_callback(
                algorithm_name,
                "completed",
                1.0,
                metrics
            )
            
        simulation_results["phases"] = phase_rows
        simulation_results["windows"] = window_rows

        raw_results[algorithm_name] = simulation_results

    fingerprint_source = {
        "scenario": scenario,
        "duration": duration,
        "seed": seed,
        "algorithms": sorted(algorithms),
        "total_requests": len(original_requests),
        "scaling": enable_scaling,
        "scale_out": scale_out_threshold,
        "scale_in": scale_in_threshold,
        "cooldown": scaling_cooldown,
        "interval": scaling_interval,
        "cap": placement_cap,
        "standby": standby_server_count,
        "segments": workload_segments,
        "network_delay": network_delay,
        "capacity_min": capacity_min,
        "capacity_max": capacity_max,
        "locality": locality_enabled,
        "locality_gain": locality_gain,
        "locality_cross_decay": locality_cross_decay,
        "locality_decay_per_second": locality_decay_per_second,
        "locality_max_speedup": locality_max_speedup
    }

    run_fingerprint = hashlib.sha1(
        json.dumps(fingerprint_source, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]

    return {
        "run_fingerprint": run_fingerprint,
        "scenario": scenario,
        "duration": duration,
        "seed": seed,
        "total_requests": len(original_requests),
        "algorithms": list(algorithms),
        "scaling_enabled": enable_scaling,
        "scaling_settings": {
            "capacity_controller": capacity_controller,
            "cold_start_seconds": cold_start_seconds,
            "cold_start_fraction": cold_start_fraction,
            "scale_out_threshold": scale_out_threshold,
            "scale_in_threshold": scale_in_threshold,
            "cooldown_seconds": scaling_cooldown,
            "scaling_interval": scaling_interval,
            "placement_cap": placement_cap
        },
        "workload": workload,
        "metrics": results,
        "raw_results": raw_results
    }