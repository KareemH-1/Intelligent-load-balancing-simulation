
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.simulation_engine import SimulationEngine
from simulation.request_generator import RequestGenerator
from simulation.algorithms.round_robin import RoundRobin

from ai.forecasting.predictor import GRUPredictor
from simulation.predictive_resource_manager import PredictiveResourceManager


historical_loader = HistoricalDataLoader(
    data_path="Data/historical_server_resources.csv"
)

predictor = GRUPredictor(
    data_path="Data/historical_server_resources.csv",
    model_path="models/gru_forecaster.pth"
)

resource_manager = PredictiveResourceManager(
    predictor=predictor,
    scale_out_threshold=25.0,
    scale_in_threshold=15.0,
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

# Run the simulation
results = engine.run(duration=7200)

# Display results
print("\nPREDICTIVE SCALING RESULTS")

print("Total scaling evaluations:", len(results["scaling_history"]))

for event in results["scaling_history"]:
    print(
        f"Time: {event['timestamp']} | "
        f"Action: {event['action']} | "
        f"Server: {event['server_id']} | "
        f"Predicted CPU: {event['predicted_cpu_pct']}% | "
        f"Predicted Memory: {event['predicted_memory_pct']}% | "
        f"Reason: {event['reason']}"
    )

print("\nSERVER STATUS")

for vm_id, server in engine.servers.items():
    print(
        f"VM {vm_id} | "
        f"Standby: {server.is_standby} | "
        f"Active: {server.is_active}"
    )

print("\nPREDICTIVE SCALING TEST COMPLETED")
