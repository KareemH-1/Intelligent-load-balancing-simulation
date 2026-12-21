
from ai.forecasting.dataset import HistoricalSequenceBuilder


builder = HistoricalSequenceBuilder()

datasets = builder.build_sequences()

print("GRU DATASET SUMMARY")
print("-------------------")

for split_name, dataset in datasets.items():
    print(f"{split_name.capitalize()} samples: {len(dataset)}")

    inputs, targets = dataset[0]

    print("Input shape:", tuple(inputs.shape))
    print("Target shape:", tuple(targets.shape))
    print("First input observation:", inputs[0].tolist())
    print("Target:", targets.tolist())
    print()

assert datasets["train"][0][0].shape == (12, 2)
assert datasets["train"][0][1].shape == (2,)

print("All dataset tests passed.")
