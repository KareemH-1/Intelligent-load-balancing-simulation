
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ai.forecasting.gru_model import GRUForecaster


class GRUPredictor:
    def __init__(
        self,
        data_path="Data/historical_server_resources.csv",
        model_path="models/gru_forecaster.pth",
        sequence_length=12
    ):
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.sequence_length = sequence_length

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

    def predict(self, timestamp):
        if self.data is None:
            self.load_data()

        predictions = {}

        for vm_id in sorted(self.data["VM_ID"].unique()):
            vm_data = self.data[
                (self.data["VM_ID"] == vm_id)
                & (self.data["timestamp_seconds"] <= timestamp)
            ].tail(self.sequence_length)

            if len(vm_data) != self.sequence_length:
                continue

            if not vm_data["observation_available"].all():
                continue

            features = vm_data[
                ["cpu_usage_pct", "memory_usage_pct"]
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
                "forecast_timestamp": timestamp + 300
            }

        return predictions
