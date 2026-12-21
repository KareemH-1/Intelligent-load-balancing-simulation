
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.simulation_engine import SimulationEngine
from simulation.request_generator import RequestGenerator
from simulation.algorithms.registry import algorithm_registry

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

algorithm = algorithm_registry.create("DQN")

engine = SimulationEngine(
    historical_loader=historical_loader,
    algorithm=algorithm,
    requests=requests,
    resource_manager=resource_manager,
    standby_server_count=3
)

results = engine.run(duration=7200)

print("\nDQN INTEGRATION RESULTS")

print("Total requests:", results["total_requests"])
print("Completed requests:", results["completed_count"])
print("Rejected requests:", results["rejected_count"])
print("Pending requests:", results["pending_count"])
print("Throughput:", results["throughput"])

print("\nDQN TRAINING RESULTS")

print("State size:", algorithm.state_builder.state_size)
print("Action size:", algorithm.state_builder.action_size)
print("Replay buffer size:", len(algorithm.replay_buffer))
print("Stored transitions:", algorithm.transition_manager.stored_transitions)
print("Discarded transitions:", algorithm.transition_manager.discarded_transitions)
print("Learning steps:", algorithm.agent.learning_steps)
print("Final epsilon:", algorithm.agent.epsilon)

print("\nPREDICTIVE SCALING RESULTS")

print("Scaling evaluations:", len(results["scaling_history"]))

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
        f"Active: {server.is_active} | "
        f"Completed: {server.completed_requests}"
    )



print("========================================" * 2)
if algorithm.agent.loss_history:
    print(
        "Average loss:",
        sum(algorithm.agent.loss_history)
        / len(algorithm.agent.loss_history)
    )

    print(
        "First 100 updates average loss:",
        sum(algorithm.agent.loss_history[:100])
        / min(100, len(algorithm.agent.loss_history))
    )

    print(
        "Last 100 updates average loss:",
        sum(algorithm.agent.loss_history[-100:])
        / min(100, len(algorithm.agent.loss_history))
    )
print("\nDQN INTEGRATION TEST COMPLETED")



