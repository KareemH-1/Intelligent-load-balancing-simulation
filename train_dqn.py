
from pathlib import Path

import torch

from simulation.historical_data_loader import HistoricalDataLoader
from simulation.simulation_engine import SimulationEngine
from simulation.request_generator import RequestGenerator
from simulation.algorithms.registry import algorithm_registry

from ai.forecasting.predictor import GRUPredictor
from simulation.predictive_resource_manager import PredictiveResourceManager


EPISODES = 3
DURATION = 7200
ARRIVAL_RATE = 0.5


historical_loader = HistoricalDataLoader(
    data_path="Data/historical_server_resources.csv"
)

predictor = GRUPredictor(
    data_path="Data/historical_server_resources.csv",
    model_path="models/gru_forecaster.pth"
)

algorithm = algorithm_registry.create("DQN")


print("\nDQN TRAINING STARTED")

for episode in range(EPISODES):

    print(f"\n========== EPISODE {episode + 1}/{EPISODES} ==========")

    request_generator = RequestGenerator(seed=42 + episode)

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

    if algorithm.agent is None:
        initial_loss_count = 0
    else:
        initial_loss_count = len(algorithm.agent.loss_history)
    
    results = engine.run(duration=DURATION)

    episode_losses = algorithm.agent.loss_history[
        initial_loss_count:
    ]

    average_loss = None

    if episode_losses:
        average_loss = sum(episode_losses) / len(episode_losses)

    print("Total requests:", results["total_requests"])
    print("Completed:", results["completed_count"])
    print("Rejected:", results["rejected_count"])
    print("Pending:", results["pending_count"])
    print("Throughput:", results["throughput"])

    print("Stored transitions:", algorithm.transition_manager.stored_transitions)
    print("Learning steps:", algorithm.agent.learning_steps)
    print("Episode training updates:", len(episode_losses))
    print("Average loss:", average_loss)
    print("Epsilon:", algorithm.agent.epsilon)

Path("models").mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "policy_network": algorithm.agent.policy_network.state_dict(),
        "target_network": algorithm.agent.target_network.state_dict(),
        "optimizer": algorithm.agent.optimizer.state_dict(),
        "epsilon": algorithm.agent.epsilon,
        "learning_steps": algorithm.agent.learning_steps,
        "state_size": algorithm.agent.state_size,
        "action_size": algorithm.agent.action_size
    },
    "models/dqn_checkpoint.pth"
)

print("\nDQN TRAINING COMPLETED")
print("Checkpoint saved: models/dqn_checkpoint.pth")
print("Total learning steps:", algorithm.agent.learning_steps)
print("Final epsilon:", algorithm.agent.epsilon)
