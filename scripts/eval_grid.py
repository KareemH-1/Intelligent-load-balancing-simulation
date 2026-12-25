"""Run evaluation cells and append them to results/locality_grid.csv."""

import argparse
import json
import os

import pandas as pd

from dashboard.experiment_runner import run_experiment

COLUMNS = [
    "phase", "seed", "shape", "algorithm", "temperature", "start",
    "completion", "unserved", "coverage", "mean", "p95", "cv",
    "server_seconds", "switches", "decisions", "switch_rate",
    "rule_agreement"
]

ROWS_PATH = "results/locality_grid.csv"


class SwitchMeter:
    """Wrap a router and record how often the choice changes machine."""

    def __init__(self, algorithm):
        self.algorithm = algorithm
        self.last_vm = None
        self.switches = 0
        self.decisions = 0
        self.agrees_rule = 0

    def __getattr__(self, name):
        return getattr(self.algorithm, name)

    def select_server(self, request, servers):
        # The rule's own choice, for the agreement count: lowest
        # (waiting + 1) / service rate, ties by vm_id.
        rule_vm = None
        rule_value = None

        for server in servers:
            waiting = len(server.active_requests) + len(server.request_queue)
            rate = 1.0
            if server.locality is not None:
                rate = server.locality.speed(
                    server.vm_id, request.request_type, None
                )
            value = (waiting + 1.0) / rate
            if rule_value is None or value < rule_value - 1e-9 or (
                abs(value - rule_value) <= 1e-9
                and server.vm_id < rule_vm
            ):
                rule_value = value
                rule_vm = server.vm_id

        selected = self.algorithm.select_server(request, servers)

        self.decisions += 1

        if selected is not None:
            if getattr(selected, "vm_id", None) == rule_vm:
                self.agrees_rule += 1
            vm_id = getattr(selected, "vm_id", None)
            if self.last_vm is not None and vm_id != self.last_vm:
                self.switches += 1
            self.last_vm = vm_id

        return selected


_original_create = None


def install_meter():
    """Route every algorithm the experiment runner creates through the meter."""
    global _original_create

    if _original_create is not None:
        return

    import dashboard.experiment_runner as runner

    _original_create = runner.create_algorithm

    def create(algorithm_name, checkpoint_path=None, temperature=None):
        algorithm = _original_create(algorithm_name, checkpoint_path, temperature)
        meter = SwitchMeter(algorithm)
        create.meters[algorithm_name] = meter
        return meter

    create.meters = {}
    runner.create_algorithm = create


def run_cell(phase, seed, shape, algorithms, start, duration, temperature,
             checkpoint, extra=None):
    install_meter()

    import dashboard.experiment_runner as runner

    runner.create_algorithm.meters = {}

    settings = dict(
        algorithms=algorithms,
        scenario=shape,
        duration=duration,
        arrival_rate=0.5,
        seed=seed,
        enable_scaling=False,
        placement_cap=2.0,
        burst_rate=2.5,
        burst_start=duration // 3,
        burst_duration=duration // 3,
        period_seconds=600,
        amplitude=0.8,
        network_delay=5.0,
        capacity_min=0.6,
        capacity_max=1.6,
        locality_enabled=True,
        start_timestamp=start,
        dqn_checkpoint=checkpoint,
        dqn_temperature=temperature
    )

    if extra:
        settings.update(extra)

    experiment = run_experiment(**settings)

    rows = []

    for metrics in experiment["metrics"]:
        meter = runner.create_algorithm.meters.get(metrics["algorithm"])

        switches = meter.switches if meter is not None else None
        decisions = meter.decisions if meter is not None else None

        rows.append({
            "phase": phase,
            "seed": seed,
            "shape": shape,
            "algorithm": metrics["algorithm"],
            "temperature": temperature,
            "start": start,
            "completion": round(metrics["completion_rate_pct"], 3),
            "unserved": metrics.get("unserved_requests"),
            "coverage": metrics.get("latency_coverage_pct"),
            "mean": round(float(metrics["average_response_time"]), 3),
            "p95": round(float(metrics["p95_response_time"]), 3),
            "cv": round(float(metrics["load_imbalance_cv_pct"]), 3),
            "server_seconds": round(float(metrics["server_seconds"]), 1),
            "switches": switches,
            "decisions": decisions,
            "switch_rate": (
                round(100.0 * switches / decisions, 2)
                if switches is not None and decisions else None
            ),
            "rule_agreement": (
                round(100.0 * meter.agrees_rule / decisions, 2)
                if meter is not None and decisions else None
            )
        })

    return rows


def append_rows(rows):
    table = pd.DataFrame(rows, columns=COLUMNS)

    if os.path.exists(ROWS_PATH):
        previous = pd.read_csv(ROWS_PATH)
        table = pd.concat([previous, table], ignore_index=True)

    table = table.drop_duplicates(
        subset=["phase", "seed", "shape", "algorithm", "temperature", "start"],
        keep="last"
    )

    table.to_csv(ROWS_PATH, index=False)

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="probe")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shapes", default="saturation")
    parser.add_argument("--algorithms", default=(
        "DQN,Shortest Queue,Locality Greedy,Round Robin,"
        "Power of Two Choices,Least Connections"
    ))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--start", type=int, default=1376318400)
    parser.add_argument("--duration", type=int, default=900)
    parser.add_argument("--checkpoint", default="models/router_locality.pth")
    args = parser.parse_args()

    algorithms = [name.strip() for name in args.algorithms.split(",") if name.strip()]

    for shape in args.shapes.split(","):
        rows = run_cell(
            args.phase, args.seed, shape, algorithms, args.start,
            args.duration, args.temperature, args.checkpoint
        )

        for row in rows:
            print(json.dumps(row), flush=True)

        append_rows(rows)


if __name__ == "__main__":
    main()
