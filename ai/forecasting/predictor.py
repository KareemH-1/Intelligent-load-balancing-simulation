
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ai.forecasting.features import FEATURE_NAMES, build_feature_frame
from ai.forecasting.gru_model import GRUForecaster


class GRUPredictor:
    def __init__(
        self,
        data_path="Data/historical_server_resources.csv",
        model_path="models/gru_forecaster.pth",
        sequence_length=12,
        cache_seconds=60,
        horizon_steps=3,
        step_seconds=300
    ):
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.sequence_length = sequence_length
        self.horizon_steps = int(horizon_steps)
        self.step_seconds = int(step_seconds)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = GRUForecaster().to(self.device)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"GRU model not found: {self.model_path}"
            )

        self.model.load_state_dict(
            torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.eval()

        self.data = None
        self.feature_frames = None

        # The forecast changes on a 300 s grid, so it is cached per minute.
        self.cache_seconds = cache_seconds
        self.feature_names = list(FEATURE_NAMES)
        self._cache = {}
        self._window_cache = None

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

        self.data["observation_available"] = (
            self.data["observation_available"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        )

        for column in ["cpu_usage_pct", "memory_usage_pct"]:
            self.data[column] = pd.to_numeric(
                self.data[column],
                errors="coerce"
            )

        self.data = self.data.sort_values(
            ["VM_ID", "timestamp_seconds"]
        )

        self.feature_frames = build_feature_frame(self.data)

    def predict(self, timestamp):
        if self.data is None:
            self.load_data()

        bucket = int(timestamp // self.cache_seconds)

        if bucket in self._cache:
            return self._cache[bucket]

        predictions = self._compute(bucket * self.cache_seconds)

        if len(self._cache) > 512:
            self._cache.clear()

        self._cache[bucket] = predictions

        return predictions

    def _compute(self, timestamp):
        predictions = {}

        for vm_id in sorted(self.data["VM_ID"].unique()):
            vm_frame = self.feature_frames[int(vm_id)]

            vm_data = vm_frame[
                vm_frame.index <= timestamp
            ].tail(self.sequence_length)

            if len(vm_data) != self.sequence_length:
                continue

            if not vm_data["observation_available"].all():
                continue

            features = vm_data[
                self.feature_names
            ].to_numpy(dtype=np.float32)

            if not np.isfinite(features).all():
                continue

            inputs = torch.tensor(
                features / 100.0,
                dtype=torch.float32
            ).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(inputs)

            predicted_values = (
                output.squeeze(0).cpu().numpy() * 100.0
            )

            predictions[int(vm_id)] = {
                "predicted_cpu_pct": float(
                    np.clip(predicted_values[0], 0.0, 100.0)
                ),
                "predicted_memory_pct": float(
                    np.clip(predicted_values[1], 0.0, 100.0)
                ),
                "prediction_timestamp": timestamp,
                "forecast_timestamp": (
                    timestamp + self.horizon_steps * self.step_seconds
                )
            }

        return predictions
