
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ai.forecasting.features import FEATURE_NAMES, build_feature_frame


class GRUForecastDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


class HistoricalSequenceBuilder:
    def __init__(
        self,
        data_path="Data/historical_server_resources.csv",
        sequence_length=12,
        horizon_steps=3
    ):
        self.data_path = Path(data_path)
        self.sequence_length = sequence_length
        self.horizon_steps = int(horizon_steps)

        self.features = list(FEATURE_NAMES)

        self.data = None
        self.timestamps = None
        self.vm_ids = None

    def load_data(self):
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Historical dataset not found: {self.data_path}"
            )

        self.data = pd.read_csv(self.data_path)

        required_columns = {
            "timestamp_seconds",
            "VM_ID",
            "observation_available",
            "cpu_usage_pct",
            "memory_usage_pct"
        }

        missing_columns = required_columns - set(self.data.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        if self.data.duplicated(
            ["timestamp_seconds", "VM_ID"]
        ).any():
            raise ValueError(
                "Duplicate timestamp and VM combinations found."
            )

        self.data["observation_available"] = (
            self.data["observation_available"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        )

        for feature in ["cpu_usage_pct", "memory_usage_pct"]:
            self.data[feature] = pd.to_numeric(
                self.data[feature],
                errors="coerce"
            )

        self.timestamps = np.sort(
            self.data["timestamp_seconds"].unique()
        )

        self.vm_ids = sorted(
            self.data["VM_ID"].unique().tolist()
        )

        if len(self.timestamps) <= self.sequence_length:
            raise ValueError(
                "Not enough timestamps to build sequences."
            )

        self.data = self.data.sort_values(
            ["VM_ID", "timestamp_seconds"]
        )

    def build_sequences(self):
        if self.data is None:
            self.load_data()

        timestamp_count = len(self.timestamps)

        train_end = int(timestamp_count * 0.70)
        validation_end = int(timestamp_count * 0.85)

        splits = {
            "train": (0, train_end),
            "validation": (train_end, validation_end),
            "test": (validation_end, timestamp_count)
        }

        split_inputs = {
            "train": [],
            "validation": [],
            "test": []
        }

        split_targets = {
            "train": [],
            "validation": [],
            "test": []
        }

        feature_frames = build_feature_frame(self.data)

        for vm_id in self.vm_ids:
            vm_data = feature_frames[vm_id].reindex(self.timestamps)

            feature_values = vm_data[
                self.features
            ].to_numpy(dtype=np.float32)

            available = (
                vm_data["observation_available"]
                .fillna(False)
                .to_numpy(dtype=bool)
            )

            for split_name, boundaries in splits.items():
                split_start, split_end = boundaries

                for target_index in range(
                    max(
                        self.sequence_length + self.horizon_steps,
                        split_start
                    ),
                    split_end
                ):
                    # The target is horizon_steps ahead of the last input.
                    input_end = target_index - self.horizon_steps

                    input_start = input_end - self.sequence_length

                    input_values = feature_values[
                        input_start:input_end
                    ]

                    # Targets stay CPU and memory only: the other features
                    # describe the window, they are not forecast.
                    target_values = feature_values[
                        target_index
                    ][:2]

                    input_available = available[
                        input_start:input_end
                    ]

                    target_available = available[
                        target_index
                    ]

                    if not input_available.all():
                        continue

                    if not target_available:
                        continue

                    if not np.isfinite(input_values).all():
                        continue

                    if not np.isfinite(target_values).all():
                        continue

                    split_inputs[split_name].append(
                        input_values / 100.0
                    )

                    split_targets[split_name].append(
                        target_values / 100.0
                    )

        datasets = {}

        for split_name in splits:
            if not split_inputs[split_name]:
                raise ValueError(
                    f"No valid sequences generated for {split_name}."
                )

            inputs = np.array(
                split_inputs[split_name],
                dtype=np.float32
            )

            targets = np.array(
                split_targets[split_name],
                dtype=np.float32
            )

            datasets[split_name] = GRUForecastDataset(
                inputs,
                targets
            )

        return datasets
