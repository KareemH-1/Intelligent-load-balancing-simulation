
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.simulation_engine import SimulationEngine
from simulation.request_generator import RequestGenerator
from simulation.algorithms.round_robin import RoundRobin
from simulation.predictive_resource_manager import PredictiveResourceManager


class FakePredictor:
    sequence_length = 12

    def predict(self, timestamp):
        return {
            vm_id: {
                "predicted_cpu_pct": 10.0,
                "predicted_memory_pct": 10.0,
                "prediction_timestamp": timestamp,
                "forecast_timestamp": timestamp + 300
            }
            for vm_id in range(20)
        }


historical_loader = HistoricalDataLoader(
    data_path="Data/historical_server_resources.csv"
)

predictor = FakePredictor()

resource_manager = PredictiveResourceManager(
    predictor=predictor,
    scale_out_threshold=80.0,
    scale_in_threshold=50.0,
    cooldown_seconds=600
)

request_generator = RequestGenerator(seed=42)

requests = request_generator.generate_steady(
    duration=7200,
    arrival_rate=0.5
)

engine = SimulationEngine(
    historical_loader=historical_loader,
    algorithm=RoundRobin(),
    requests=requests,
    resource_manager=resource_manager,
    standby_server_count=3
)

standby_servers = [
    server
    for server in engine.servers.values()
    if server.is_standby
]

standby = standby_servers[0]

assert standby.activate()

print("Before scale-in:")
print("Standby server:", standby.vm_id)
print("Active:", standby.is_active)

timestamp = engine.start_timestamp + 3600

decision = resource_manager.evaluate(
    timestamp,
    engine.servers
)

print("\nResource manager decision:")
print(decision)

assert decision["action"] == "scale_in"

assert standby.deactivate()

resource_manager.record_scaling(timestamp)

print("\nAfter scale-in:")
print("Standby server:", standby.vm_id)
print("Active:", standby.is_active)
print("Available:", standby.is_available)
print("Last scaling time:", resource_manager.last_scaling_time)

assert not standby.is_active
assert not standby.is_available
assert resource_manager.last_scaling_time == timestamp

print("\nAll scale-in tests passed.")
