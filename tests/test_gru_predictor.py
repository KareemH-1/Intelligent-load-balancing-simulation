
from ai.forecasting.predictor import GRUPredictor

 
predictor = GRUPredictor()

predictor.load_data()

timestamps = sorted(
    predictor.data["timestamp_seconds"].unique()
)

test_timestamp = timestamps[20]

predictions = predictor.predict(test_timestamp)

print("GRU PREDICTION TEST")
print("-------------------")
print("Historical timestamp:", test_timestamp)
print("Forecast timestamp:", test_timestamp + 300)
print("VMs with predictions:", len(predictions))
print()

for vm_id, prediction in predictions.items():
    print(
        f"VM {vm_id}: "
        f"CPU = {prediction['predicted_cpu_pct']:.2f}%, "
        f"Memory = {prediction['predicted_memory_pct']:.2f}%"
    )

assert len(predictions) > 0

for prediction in predictions.values():
    assert 0 <= prediction["predicted_cpu_pct"] <= 100
    assert 0 <= prediction["predicted_memory_pct"] <= 100

print()
print("GRU predictor test passed.")
