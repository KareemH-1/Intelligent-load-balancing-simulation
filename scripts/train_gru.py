
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ai.forecasting.dataset import HistoricalSequenceBuilder
from ai.forecasting.gru_model import GRUForecaster


BATCH_SIZE = 512
EPOCHS = 15
LEARNING_RATE = 0.001
PATIENCE = 3

MODEL_PATH = Path("models/gru_forecaster.pth")
RESULTS_PATH = Path("test_Res/gru_test_results.txt")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device, "| cuda available:", torch.cuda.is_available())

builder = HistoricalSequenceBuilder()
datasets = builder.build_sequences()

train_loader = DataLoader(
    datasets["train"],
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    datasets["validation"],
    batch_size=BATCH_SIZE,
    shuffle=False
)


test_loader = DataLoader(
    datasets["test"],
    batch_size=BATCH_SIZE,
    shuffle=False
)

model = GRUForecaster().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def evaluate(loader):
    model.eval()

    total_loss = 0.0
    total_samples = 0
    absolute_errors = []
    squared_errors = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            total_loss += loss.item() * inputs.size(0)
            total_samples += inputs.size(0)

            errors = (predictions - targets) * 100.0

            absolute_errors.append(
                errors.abs()
            )

            squared_errors.append(
                errors ** 2
            )

    all_absolute_errors = torch.cat(
        absolute_errors
    )

    all_squared_errors = torch.cat(
        squared_errors
    )

    mae = all_absolute_errors.mean().item()

    rmse = torch.sqrt(
        all_squared_errors.mean()
    ).item()

    return total_loss / total_samples, mae, rmse


best_validation_loss = float("inf")
epochs_without_improvement = 0

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

for epoch in range(EPOCHS):
    model.train()

    total_training_loss = 0.0
    total_samples = 0

    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        predictions = model(inputs)

        loss = criterion(predictions, targets)

        loss.backward()

        optimizer.step()

        total_training_loss += (
            loss.item() * inputs.size(0)
        )

        total_samples += inputs.size(0)

    training_loss = (
        total_training_loss / total_samples
    )

    validation_loss, validation_mae, validation_rmse = (
        evaluate(validation_loader)
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {training_loss:.6f} | "
        f"Validation Loss: {validation_loss:.6f} | "
        f"MAE: {validation_mae:.3f}% | "
        f"RMSE: {validation_rmse:.3f}%"
    )

    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping.")
        break


print()
print("Training completed.")
print("Best validation loss:", best_validation_loss)
print("Saved model:", MODEL_PATH)


model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)

test_loss, test_mae, test_rmse = evaluate(test_loader)

print()
print("FINAL TEST RESULTS")
print("-------------------")
print(f"Test Loss: {test_loss:.6f}")
print(f"Test MAE: {test_mae:.3f}%")
print(f"Test RMSE: {test_rmse:.3f}%")


baseline_absolute_errors = []
baseline_squared_errors = []

with torch.no_grad():
    for inputs, targets in test_loader:
        baseline_predictions = inputs[:, -1, :2]

        errors = (
            baseline_predictions - targets
        ) * 100.0

        baseline_absolute_errors.append(errors.abs())
        baseline_squared_errors.append(errors ** 2)

baseline_mae = torch.cat(
    baseline_absolute_errors
).mean().item()

baseline_rmse = torch.sqrt(
    torch.cat(baseline_squared_errors).mean()
).item()

print()
print("PERSISTENCE BASELINE")
print("--------------------")
print(f"Baseline MAE: {baseline_mae:.3f}%")
print(f"Baseline RMSE: {baseline_rmse:.3f}%")

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(RESULTS_PATH, "w") as handle:
    handle.write("GRU FORECASTER\n")
    handle.write("=============\n\n")
    handle.write(f"Device: {device} (cuda available: {torch.cuda.is_available()})\n")
    handle.write(f"Input features: {builder.features}\n")
    handle.write(f"Sequence length: {builder.sequence_length}\n")
    handle.write(f"Horizon (steps ahead): {builder.horizon_steps}\n")
    handle.write(f"Epochs run: {EPOCHS}\n")
    handle.write(f"Best validation loss: {best_validation_loss:.6f}\n\n")
    handle.write("Test split (last 15% of timestamps, same split as before)\n")
    handle.write(f"GRU MAE: {test_mae:.3f}%\n")
    handle.write(f"Persistence MAE: {baseline_mae:.3f}%\n")
    handle.write(f"GRU RMSE: {test_rmse:.3f}%\n")
    handle.write(f"Persistence RMSE: {baseline_rmse:.3f}%\n")
    handle.write(
        f"MAE improvement: {(baseline_mae - test_mae) / baseline_mae * 100:.2f}%\n"
    )

print()
print("MODEL COMPARISON")
print("----------------")
print(f"GRU MAE: {test_mae:.3f}%")
print(f"Baseline MAE: {baseline_mae:.3f}%")
print(f"GRU RMSE: {test_rmse:.3f}%")
print(f"Baseline RMSE: {baseline_rmse:.3f}%")

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(RESULTS_PATH, "w") as handle:
    handle.write("GRU FORECASTER\n")
    handle.write("=============\n\n")
    handle.write(f"Device: {device} (cuda available: {torch.cuda.is_available()})\n")
    handle.write(f"Input features: {builder.features}\n")
    handle.write(f"Sequence length: {builder.sequence_length}\n")
    handle.write(f"Horizon (steps ahead): {builder.horizon_steps}\n")
    handle.write(f"Epochs run: {EPOCHS}\n")
    handle.write(f"Best validation loss: {best_validation_loss:.6f}\n\n")
    handle.write("Test split (last 15% of timestamps, same split as before)\n")
    handle.write(f"GRU MAE: {test_mae:.3f}%\n")
    handle.write(f"Persistence MAE: {baseline_mae:.3f}%\n")
    handle.write(f"GRU RMSE: {test_rmse:.3f}%\n")
    handle.write(f"Persistence RMSE: {baseline_rmse:.3f}%\n")
    handle.write(
        f"MAE improvement: {(baseline_mae - test_mae) / baseline_mae * 100:.2f}%\n"
    )