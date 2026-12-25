"""Train the learned router on wide, varied workloads.

Usage: python3 train_router_wide.py [episodes] [out] [max_seconds] [seed]

Reward: completion outcome, plus -1.0 for a request placed and never started,
plus -0.5 * min(processing_time / execution_time, 3) / 3.
"""

import json
import random
import sys
import time

import numpy as np
import torch

from ai.forecasting.predictor import GRUPredictor
from simulation.algorithms.registry import algorithm_registry
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.predictive_resource_manager import PredictiveResourceManager
from simulation.request_generator import RequestGenerator
from simulation.simulation_engine import SimulationEngine

EPISODE_SECONDS = 1200
SHAPES = ["steady", "burst", "saturation", "periodic"]


def build_episode(shape, duration, rng):
    """One workload, with its rates drawn from the wide ranges above."""
    generator = RequestGenerator(seed=int(rng.integers(0, 10 ** 6)))

    if shape == "steady":
        rate = float(rng.uniform(0.2, 3.0))
        return generator.generate_variable(duration, [(0, duration, rate)]), {
            "rate": round(rate, 3)
        }

    if shape == "burst":
        base = float(rng.uniform(0.2, 1.2))
        peak = float(rng.uniform(2.0, 6.0))
        start = float(rng.uniform(0.25, 0.45)) * duration
        length = float(rng.uniform(0.25, 0.5)) * duration
        end = min(duration, start + length)
        segments = [(0, start, base), (start, end, peak), (end, duration, base)]
        return generator.generate_variable(duration, segments), {
            "base": round(base, 3), "peak": round(peak, 3),
            "start": round(start, 1), "end": round(end, 1)
        }

    if shape == "saturation":
        step = duration / 4
        rates = [
            float(rng.uniform(1.0, 3.0)),
            float(rng.uniform(4.0, 8.0)),
            float(rng.uniform(8.0, 14.0)),
            float(rng.uniform(2.0, 5.0)),
        ]
        segments = [
            (index * step, (index + 1) * step, rate)
            for index, rate in enumerate(rates)
        ]
        return generator.generate_variable(duration, segments), {
            "rates": [round(rate, 2) for rate in rates]
        }

    base = float(rng.uniform(0.4, 1.6))
    amplitude = float(rng.uniform(0.4, 0.9))
    period = float(rng.uniform(300.0, 900.0))
    slices = 40
    step = duration / slices
    segments = []

    for index in range(slices):
        start = index * step
        end = (index + 1) * step
        middle = (start + end) / 2
        wave = np.sin(2 * np.pi * middle / period)
        segments.append((start, end, max(0.05, base * (1 + amplitude * wave))))

    return generator.generate_variable(duration, segments), {
        "base": round(base, 3), "amplitude": round(amplitude, 3),
        "period": round(period, 1)
    }


def main():
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    out = sys.argv[2] if len(sys.argv) > 2 else "models/router_wide.pth"
    max_seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 95.0
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rng = np.random.default_rng(seed + 17)

    loader = HistoricalDataLoader("Data/historical_server_resources.csv")
    predictor = GRUPredictor(
        "Data/historical_server_resources.csv", "models/gru_forecaster.pth"
    )

    algorithm = algorithm_registry.create(
        "DQN", training=True, epsilon=1.0, epsilon_decay=0.99995
    )

    start_episode = 0
    history = []

    try:
        saved = torch.load(out, map_location="cpu", weights_only=False)
        start_episode = saved.get("episode", -1) + 1
        history = saved.get("history", [])
        algorithm.checkpoint_path = out
        rng = np.random.default_rng(seed + 17 + start_episode)
    except FileNotFoundError:
        pass

    began = time.time()
    episode = start_episode

    while episode < episodes:
        if time.time() - began > max_seconds:
            break

        shape = SHAPES[episode % len(SHAPES)]
        requests, spec = build_episode(shape, EPISODE_SECONDS, rng)

        manager = PredictiveResourceManager(
            predictor=predictor,
            scale_out_threshold=25,
            scale_in_threshold=15,
            cooldown_seconds=600
        )

        engine = SimulationEngine(
            historical_loader=loader,
            algorithm=algorithm,
            requests=requests,
            resource_manager=manager,
            standby_server_count=3,
            predictor=predictor,
            scaling_interval=60,
            placement_cap=2.0,
            cold_start_seconds=300.0,
            cold_start_fraction=0.3,
            network_delay=5.0,
            capacity_min=0.6,
            capacity_max=1.6,
            locality_enabled=False
        )

        algorithm.episode_return = 0.0
        algorithm.decisions = 0
        algorithm.spread_total = 0.0
        algorithm.spread_samples = 0
        algorithm.stranded_scored = 0
        algorithm.completion_reward_sum = 0.0
        algorithm.completion_reward_count = 0
        algorithm.stranded_reward_sum = 0.0

        results = engine.run(duration=EPISODE_SECONDS)

        record = {
            "episode": episode,
            "shape": shape,
            "spec": spec,
            "requests": results["total_requests"],
            "completion_rate_pct": round(
                results["completed_count"] / results["total_requests"] * 100, 3
            ),
            "return": round(algorithm.episode_return, 2),
            "completion_reward_mean": round(
                algorithm.completion_reward_sum
                / max(algorithm.completion_reward_count, 1), 3),
            "stranded_count": algorithm.stranded_scored,
            "stranded_reward_mean": (
                round(algorithm.stranded_reward_sum
                      / max(algorithm.stranded_scored, 1), 3)
                if algorithm.stranded_scored else None),
            "stranded_reward_total": round(algorithm.stranded_reward_sum, 1),
            "decisions": algorithm.decisions,
            "epsilon": round(algorithm.agent.epsilon, 4),
            "learning_steps": algorithm.agent.learning_steps
        }

        history.append(record)

        algorithm.agent.save(out, extra={"episode": episode, "history": history})

        with open("results/router_wide_curve.jsonl", "a") as handle:
            handle.write(json.dumps(record) + "\n")

        print(json.dumps(record), flush=True)

        episode += 1

    print(json.dumps({
        "status": "done" if episode >= episodes else "paused",
        "next_episode": episode,
        "episodes_done": episode
    }), flush=True)


if __name__ == "__main__":
    main()
