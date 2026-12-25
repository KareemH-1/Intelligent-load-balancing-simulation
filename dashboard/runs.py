"""Runs, the run cache, and the summary each page displays."""

import hashlib
import json
import math
from pathlib import Path

import statistics

import pandas as pd
import streamlit as st

import dashboard.experiment_runner as runner_module
from ai.dqn.scoring_algorithm import ScoringDQNAlgorithm

from dashboard.experiment_runner import (
    DQN_CHECKPOINT_PATH,
    generate_workload,
    get_predictor,
    run_experiment,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "Data" / "historical_server_resources.csv"
GRU_PATH = PROJECT_ROOT / "models" / "gru_forecaster.pth"
CACHE_DIR = PROJECT_ROOT / "results" / "presentation_cache"

LEARNED = "DQN"

# The routers registered in the project's own algorithm registry.
ALGORITHMS = [
    "DQN",
    "Shortest Queue",
    "Round Robin",
    "Power of Two Choices",
    "Least Connections",
    "Least Loaded",
    "Least CPU",
    "Least Memory",
    "Random",
    "Weighted Round Robin",
    "Weighted Least Connections",
]

# One configuration for the whole dashboard; pages differ only in the workload.
BASE = dict(
    # Thirty minutes at natural volume: rescaling a shape flattens its peaks.
    duration=1800,
    target_request_count=None,
    arrival_rate=2.0,
    # The validation seed. The test seed is in the README.
    seed=11,
    enable_scaling=False,
    scale_out_threshold=25,
    scale_in_threshold=15,
    scaling_cooldown=120,
    cold_start_seconds=60,
    placement_cap=2.0,
    capacity_min=1.0,
    capacity_max=1.0,
    locality_enabled=False,
    network_delay=0.1,
    standby_server_count=3,
)

SHAPES = {
    "steady": dict(
        label="Steady",
        blurb="2 requests a second for ten minutes",
        params=dict(scenario="steady"),
    ),
    "burst": dict(
        label="Burst",
        blurb="a four-minute surge to 8 requests a second",
        params=dict(
            scenario="burst",
            burst_start=120,
            burst_duration=240,
            burst_rate=8.0,
        ),
    ),
    "saturated": dict(
        label="Saturated",
        blurb="four steps, up to 10 requests a second",
        # No request target: this shape has to overload the pool.
        params=dict(scenario="saturation", target_request_count=None),
    ),
    "periodic": dict(
        label="Periodic",
        blurb="a three-minute cycle with two bursts on top",
        params=dict(
            scenario="periodic",
            period_seconds=180,
            amplitude=0.8,
        ),
    ),
}

SHAPE_ORDER = ["steady", "burst", "saturated", "periodic"]

BIN_SECONDS = 30


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------

def _stamp():
    """A fingerprint of the model files and the code that produces a run."""
    watched = [
        PROJECT_ROOT / DQN_CHECKPOINT_PATH,
        GRU_PATH,
        PROJECT_ROOT / "dashboard" / "experiment_runner.py",
        PROJECT_ROOT / "simulation" / "simulation_engine.py",
        PROJECT_ROOT / "simulation" / "metrics.py",
        PROJECT_ROOT / "simulation" / "predictive_resource_manager.py",
        PROJECT_ROOT / "ai" / "dqn" / "scoring_algorithm.py",
        PROJECT_ROOT / "ai" / "dqn" / "state_builder.py",
        PROJECT_ROOT / "dashboard" / "runs.py",
    ]
    parts = []
    for path in watched:
        try:
            stat = path.stat()
            parts.append(f"{path.name}:{int(stat.st_mtime)}:{stat.st_size}")
        except OSError:
            parts.append(f"{path.name}:missing")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def run_key(shape, scaling=False):
    payload = json.dumps(
        {
            "base": BASE,
            "shape": SHAPES[shape]["params"],
            "scaling": bool(scaling),
            "stamp": _stamp(),
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Rank of the learned router's pick against the analytic rule's own score
# ---------------------------------------------------------------------------

class _RankedDQN(ScoringDQNAlgorithm):
    """The shipped policy, with the rank of every choice recorded.

    The analytic rule scores a machine as (waiting requests + this one) divided
    by its service rate for this class of request. Ranking the chosen machine
    against that score says where the pick landed in the field, independently of
    how often the router changes machine.
    """

    name = "DQN"

    def select_server(self, request, servers):
        candidates = []

        for server in servers:
            rate = 1.0
            if server.locality is not None:
                rate = server.locality.speed(
                    server.vm_id, request.request_type, None
                )
            waiting = len(server.active_requests) + len(server.request_queue)
            candidates.append(
                ((waiting + 1.0) / (rate or 1.0), server.vm_id)
            )

        candidates.sort()

        chosen = super().select_server(request, servers)

        if chosen is not None and candidates:
            for position, (_, vm_id) in enumerate(candidates, start=1):
                if vm_id == chosen.vm_id:
                    self.choice_ranks.append(position)
                    self.candidate_counts.append(len(candidates))
                    break

        return chosen


def _run_with_ranks(shape, scaling=False, progress=None):
    original = runner_module.create_algorithm
    captured = []

    def patched(name, checkpoint_path=None, temperature=None):
        algorithm = original(name, checkpoint_path, temperature)
        if name == "DQN":
            algorithm.__class__ = _RankedDQN
            algorithm.choice_ranks = []
            algorithm.candidate_counts = []
            captured.append(algorithm)
        return algorithm

    runner_module.create_algorithm = patched
    try:
        settings = dict(BASE)
        settings["enable_scaling"] = bool(scaling)
        settings.update(SHAPES[shape]["params"])

        result = run_experiment(
            ALGORITHMS,
            progress_callback=progress,
            **settings,
        )
    finally:
        runner_module.create_algorithm = original

    return result, captured


def _choice_summary(captured):
    ranks = []
    counts = []
    for algorithm in captured:
        ranks.extend(getattr(algorithm, "choice_ranks", []))
        counts.extend(getattr(algorithm, "candidate_counts", []))

    if not ranks or not counts:
        return None

    candidates = max(set(counts), key=counts.count)

    return {
        "n": len(ranks),
        "mean": round(sum(ranks) / len(ranks), 2),
        "median": float(statistics.median(ranks)),
        "best_share": round(100.0 * sum(1 for r in ranks if r == 1) / len(ranks), 2),
        "top_three": round(100.0 * sum(1 for r in ranks if r <= 3) / len(ranks), 2),
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Running and summarising
# ---------------------------------------------------------------------------

def _summarise(result, shape):
    duration = float(result["duration"])
    bins = max(1, int(math.ceil(duration / BIN_SECONDS)))

    routers = []

    for metrics in result["metrics"]:
        name = metrics["algorithm"]
        raw = result["raw_results"][name]
        start = raw.get("start_timestamp") or 0.0

        arrivals = [0] * bins
        completions = [0] * bins

        for request in (
            raw["completed_requests"]
            + raw["rejected_requests"]
            + raw["pending_requests"]
        ):
            index = min(bins - 1, max(0, int(request.arrival_time // BIN_SECONDS)))
            arrivals[index] += 1

        for request in raw["completed_requests"]:
            if request.completion_time is None:
                continue
            index = min(
                bins - 1, max(0, int(request.completion_time // BIN_SECONDS))
            )
            completions[index] += 1

        pool = [
            [round(sample["time"], 1), sample["active_servers"]]
            for sample in raw.get("timeline", [])
        ]

        queue = [
            [round(sample["time"], 1), sample["pending_requests"]]
            for sample in raw.get("timeline", [])
        ]

        events = []
        for event in raw.get("scale_events", []):
            if event.get("event") not in {"added", "removed"}:
                continue
            events.append([
                round(event["timestamp"] - start, 1),
                1 if event["event"] == "added" else -1,
            ])

        decisions = metrics.get("decisions")
        switches = metrics.get("switch_count")

        routers.append({
            "name": name,
            "completion": round(float(metrics["completion_rate_pct"]), 2),
            "response": round(float(metrics["average_response_time"]), 2),
            "p95": round(float(metrics["p95_response_time"]), 2),
            "unserved": int(metrics["unserved_requests"]),
            "served": int(len(raw["completed_requests"])),
            "scale_out": int(metrics.get("scale_out_count") or 0),
            "scale_in": int(metrics.get("scale_in_count") or 0),
            "switch_rate": (
                round(100.0 * switches / decisions, 1)
                if decisions and switches is not None else None
            ),
            "arrivals": arrivals,
            "completions": completions,
            "pool": pool,
            "queue": queue,
            "events": events,
        })

    machines = len(result["raw_results"][ALGORITHMS[0]]["server_states"])

    return {
        "shape": shape,
        "machines": machines,
        "duration": duration,
        "seed": result["seed"],
        "total_requests": result["total_requests"],
        "bin_seconds": BIN_SECONDS,
        "scaling": bool(result["scaling_enabled"]),
        "checkpoint": Path(DQN_CHECKPOINT_PATH).name,
        "routers": routers,
    }


def _read_cache(key):
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_cache(key, summary):
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(json.dumps(summary))
    except OSError:
        pass


def get_run(shape, scaling=False, progress=None, refresh=False):
    """Run one workload shape through every router, or return the cached run."""
    key = run_key(shape, scaling)
    store = st.session_state.setdefault("runs", {})

    if not refresh and key in store:
        return store[key]

    if not refresh:
        cached = _read_cache(key)
        if cached is not None:
            store[key] = cached
            return cached

    result, captured = _run_with_ranks(shape, scaling, progress=progress)
    summary = _summarise(result, shape)
    summary["choice"] = _choice_summary(captured)
    store[key] = summary
    _write_cache(key, summary)
    return summary


def get_grid(scaling=False, progress=None):
    """The four workload shapes, one run each, in one pool configuration."""
    return {
        shape: get_run(shape, scaling=scaling, progress=progress)
        for shape in SHAPE_ORDER
    }


# ---------------------------------------------------------------------------
# Workload shape without simulating it
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def workload_profile(shape):
    """Arrivals per bin for a shape, straight from the request generator."""
    params = dict(SHAPES[shape]["params"])
    target = params.pop("target_request_count", BASE["target_request_count"])
    requests = generate_workload(
        duration=BASE["duration"],
        arrival_rate=BASE["arrival_rate"],
        seed=BASE["seed"],
        target_request_count=target,
        **params,
    )
    bins = max(1, int(math.ceil(BASE["duration"] / BIN_SECONDS)))
    counts = [0] * bins
    for request in requests:
        index = min(bins - 1, max(0, int(request.arrival_time // BIN_SECONDS)))
        counts[index] += 1
    return counts


# ---------------------------------------------------------------------------
# The machine pool, from the dataset the simulation replays
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def dataset_facts():
    """What the telemetry file actually contains."""
    frame = pd.read_csv(DATA_PATH)
    stamps = sorted(frame["timestamp_seconds"].unique())
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    gap = sorted(gaps)[len(gaps) // 2] if gaps else 0

    return {
        "rows": int(len(frame)),
        "machines": int(frame["VM_ID"].nunique()),
        "samples": int(len(stamps)),
        "step_minutes": round(gap / 60.0),
        "days": round((stamps[-1] - stamps[0]) / 86400.0),
    }


@st.cache_data(show_spinner=False)
def machine_capacities():
    frame = pd.read_csv(DATA_PATH)
    capacity = (
        frame.groupby("VM_ID")["cpu_capacity_mhz"].first().sort_values()
    )
    return [
        {"vm": int(vm), "mhz": float(mhz)}
        for vm, mhz in capacity.items()
    ]


# ---------------------------------------------------------------------------
# The forecaster, on held-out history
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def forecast_trace(vm_id=1, steps=288):
    """Predicted against actual CPU for one machine, 15 minutes ahead."""
    predictor = get_predictor()
    predictor.load_data()

    frame = predictor.data
    machine = frame[frame["VM_ID"] == vm_id].sort_values("timestamp_seconds")
    if machine.empty:
        return None

    actual_by_time = dict(
        zip(machine["timestamp_seconds"], machine["cpu_usage_pct"])
    )

    points = []

    for timestamp in list(machine["timestamp_seconds"])[-steps:]:
        prediction = predictor.predict(timestamp)
        if vm_id not in prediction:
            continue
        entry = prediction[vm_id]
        target = entry["forecast_timestamp"]
        if target not in actual_by_time:
            continue
        current = actual_by_time.get(timestamp)
        if current is None or pd.isna(current):
            continue
        points.append({
            "t": float(target),
            "issued": float(timestamp),
            "predicted": float(entry["predicted_cpu_pct"]),
            "actual": float(actual_by_time[target]),
            "current": float(current),
        })

    if not points:
        return None

    errors = [abs(p["predicted"] - p["actual"]) for p in points]
    naive = [abs(p["current"] - p["actual"]) for p in points]

    first = points[0]["t"]
    for point in points:
        point["hours"] = (point["t"] - first) / 3600.0

    return {
        "vm": vm_id,
        "points": points,
        "mae": sum(errors) / len(errors),
        "naive_mae": sum(naive) / len(naive),
        "horizon_minutes": 15,
        "span_hours": (points[-1]["t"] - first) / 3600.0,
        "count": len(points),
    }
