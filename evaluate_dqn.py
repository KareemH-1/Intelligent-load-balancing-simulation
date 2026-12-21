
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.simulation_engine import SimulationEngine
from simulation.request_generator import RequestGenerator
from simulation.algorithms.registry import algorithm_registry
from ai.forecasting.predictor import GRUPredictor
from simulation.predictive_resource_manager import PredictiveResourceManager


DURATION = 7200
ARRIVAL_RATE = 0.5
CHECKPOINT_PATH = "models/dqn_checkpoint.pth"

historical_loader = HistoricalDataLoader(
    data_path="Data/historical_server_resources.csv"
)

predictor = GRUPredictor(
    data_path="Data/historical_server_resources.csv",
    model_path="models/gru_forecaster.pth"
)

algorithm = algorithm_registry.create(
    "DQN",
    checkpoint_path=CHECKPOINT_PATH,
    training=False
)

request_generator = RequestGenerator(seed=42)

requests = request_generator.generate_steady(
    duration=DURATION,
    arrival_rate=ARRIVAL_RATE
)

resource_manager = PredictiveResourceManager(
    predictor=predictor,
    scale_out_threshold=25.0,
    scale_in_threshold=15.0,
    cooldown_seconds=600
)

engine = SimulationEngine(
    historical_loader=historical_loader,
    algorithm=algorithm,
    requests=requests,
    resource_manager=resource_manager,
    standby_server_count=3
)

print("\nDQN EVALUATION STARTED")

results = engine.run(duration=DURATION)

completed = results["completed_requests"]
rejected = results["rejected_requests"]
pending = results["pending_requests"]

print("\nDQN EVALUATION RESULTS")
print("----------------------")

print("Total requests:", results["total_requests"])
print("Completed:", len(completed))
print("Rejected:", len(rejected))
print("Pending:", len(pending))
print("Throughput:", results["throughput"])

completion_rate = (
    len(completed) / results["total_requests"]
) * 100

print("Completion rate:", round(completion_rate, 2), "%")

if completed:
    response_times = [
        request.response_time
        for request in completed
    ]

    waiting_times = [
        request.waiting_time
        for request in completed
    ]

    response_times.sort()

    p95_index = int(0.95 * (len(response_times) - 1))

    print("Average response time:", sum(response_times) / len(response_times))
    print("P95 response time:", response_times[p95_index])
    print("Average waiting time:", sum(waiting_times) / len(waiting_times))

print("\nMODEL STATUS")
print("------------")

print("Checkpoint loaded:", algorithm.checkpoint_loaded)
print("Training enabled:", algorithm.agent.training_enabled)
print("Epsilon:", algorithm.agent.epsilon)
print("Learning steps:", algorithm.agent.learning_steps)
print("Loss history entries:", len(algorithm.agent.loss_history))
print("Replay buffer size:", len(algorithm.replay_buffer))
