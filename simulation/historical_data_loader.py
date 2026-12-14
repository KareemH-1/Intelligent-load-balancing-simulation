
from pathlib import Path

import pandas as pd


class HistoricalDataLoader:
    def __init__(self, data_path="data/historical_server_resources.csv"):
        self.data_path = Path(data_path)
        self.data = None
        self.timestamps = None
        self.vm_ids = None

        self.load()

    def load(self):
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Historical dataset not found: {self.data_path}"
            )

        self.data = pd.read_csv(self.data_path)

        required_columns = {
            "timestamp_seconds",
            "VM_ID",
            "observation_available",
            "observation_age_seconds",
            "cpu_cores",
            "cpu_capacity_mhz",
            "cpu_usage_mhz",
            "cpu_usage_pct",
            "memory_capacity_kb",
            "memory_usage_kb",
            "memory_usage_pct",
            "disk_read_kb_s",
            "disk_write_kb_s",
            "network_rx_kb_s",
            "network_tx_kb_s",
        }

        missing_columns = required_columns - set(self.data.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        self.data = self.data.sort_values(
            ["timestamp_seconds", "VM_ID"]
        ).reset_index(drop=True)

        self.timestamps = sorted(
            self.data["timestamp_seconds"].unique()
        )

        self.vm_ids = sorted(
            self.data["VM_ID"].unique().tolist()
        )

        if self.data.duplicated(
            ["timestamp_seconds", "VM_ID"]
        ).any():
            raise ValueError("Duplicate timestamp and VM combinations found.")

    def get_server_states(self, timestamp):
        matching = self.data[
            self.data["timestamp_seconds"] == timestamp
        ]

        if matching.empty:
            raise ValueError(
                f"Timestamp {timestamp} does not exist in the dataset."
            )

        states = {}

        for _, row in matching.iterrows():
            vm_id = int(row["VM_ID"])

            if not row["observation_available"]:
                states[vm_id] = None
                continue

            states[vm_id] = {
                "timestamp": timestamp,
                "vm_id": vm_id,
                "observation_age_seconds": float(
                    row["observation_age_seconds"]
                ),
                "cpu_cores": float(row["cpu_cores"]),
                "cpu_capacity_mhz": float(row["cpu_capacity_mhz"]),
                "cpu_usage_mhz": float(row["cpu_usage_mhz"]),
                "cpu_usage_pct": float(row["cpu_usage_pct"]),
                "memory_capacity_kb": float(
                    row["memory_capacity_kb"]
                ),
                "memory_usage_kb": float(row["memory_usage_kb"]),
                "memory_usage_pct": float(row["memory_usage_pct"]),
                "disk_read_kb_s": float(row["disk_read_kb_s"]),
                "disk_write_kb_s": float(row["disk_write_kb_s"]),
                "network_rx_kb_s": float(row["network_rx_kb_s"]),
                "network_tx_kb_s": float(row["network_tx_kb_s"]),
            }

        return states

    def get_first_timestamp(self):
        return self.timestamps[0]

    def get_last_timestamp(self):
        return self.timestamps[-1]

    def get_vm_ids(self):
        return self.vm_ids.copy()

    def get_timestamps(self):
        return self.timestamps.copy()
