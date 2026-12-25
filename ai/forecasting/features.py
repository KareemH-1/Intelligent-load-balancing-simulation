"""Input features for the workload forecaster.

Every feature is causal: it uses only samples at or before its own timestamp.
"""

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "cpu_usage_pct",
    "memory_usage_pct",
    "cpu_rolling_mean",
    "memory_rolling_mean",
    "cpu_trend",
    "memory_trend",
    "pool_cpu_mean",
    "pool_memory_mean",
]

ROLLING_WINDOW = 12
TREND_LAG = 3


def build_feature_frame(data):
    """Return {vm_id: DataFrame indexed by timestamp with FEATURE_NAMES}."""
    frame = data.copy()

    frame["observation_available"] = (
        frame["observation_available"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )

    for column in ["cpu_usage_pct", "memory_usage_pct"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    pool = (
        frame.groupby("timestamp_seconds")[
            ["cpu_usage_pct", "memory_usage_pct"]
        ]
        .mean()
        .rename(columns={
            "cpu_usage_pct": "pool_cpu_mean",
            "memory_usage_pct": "pool_memory_mean"
        })
    )

    per_vm = {}

    for vm_id, vm_data in frame.groupby("VM_ID"):
        vm_data = vm_data.sort_values("timestamp_seconds").copy()

        cpu = vm_data["cpu_usage_pct"]
        memory = vm_data["memory_usage_pct"]

        vm_data["cpu_rolling_mean"] = cpu.rolling(
            ROLLING_WINDOW, min_periods=1
        ).mean()

        vm_data["memory_rolling_mean"] = memory.rolling(
            ROLLING_WINDOW, min_periods=1
        ).mean()

        vm_data["cpu_trend"] = (
            cpu - cpu.shift(TREND_LAG)
        ) / TREND_LAG

        vm_data["memory_trend"] = (
            memory - memory.shift(TREND_LAG)
        ) / TREND_LAG

        vm_data = vm_data.set_index("timestamp_seconds")

        vm_data = vm_data.join(pool)

        per_vm[int(vm_id)] = vm_data

    return per_vm
