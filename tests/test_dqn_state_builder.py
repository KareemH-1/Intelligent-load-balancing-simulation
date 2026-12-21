
import numpy as np

from simulation.historical_data_loader import HistoricalDataLoader
from simulation.simulation_engine import SimulationEngine
from simulation.algorithms.round_robin import RoundRobin
from simulation.request_generator import RequestGenerator

from ai.forecasting.predictor import GRUPredictor
from ai.dqn.state_builder import DQNStateBuilder


def main():
    print("Loading historical data...")

    historical_loader = HistoricalDataLoader(
        data_path="Data/historical_server_resources.csv"
    )

    timestamps = historical_loader.get_timestamps()

    if len(timestamps) < 12:
        raise ValueError("Not enough historical observations.")

    start_timestamp = timestamps[11]

    print("Loading GRU predictor...")

    predictor = GRUPredictor(
        data_path="Data/historical_server_resources.csv",
        model_path="models/gru_forecaster.pth"
    )

    print("Initializing simulation server pool...")

    engine = SimulationEngine(
        historical_loader=historical_loader,
        algorithm=RoundRobin(),
        requests=[],
        start_timestamp=start_timestamp,
        resource_manager=object(),
        standby_server_count=3
    )

    servers = engine.servers

    print("Generating request...")

    request_generator = RequestGenerator(seed=42)
    request = request_generator.generate_request(arrival_time=0)

    print("Initializing DQN state builder...")

    state_builder = DQNStateBuilder(
        servers=servers,
        predictor=predictor,
        request_types=list(RequestGenerator.REQUEST_PROFILES.keys())
    )

    print("Building state...")

    state, action_mask = state_builder.build_state(
        servers=servers,
        request=request,
        timestamp=start_timestamp
    )

    print("\nDQN STATE BUILDER RESULTS")
    print("-------------------------")

    print("Request type:", request.request_type)
    print("Server count:", len(servers))
    print("State size:", len(state))
    print("Expected state size:", state_builder.state_size)
    print("Action size:", state_builder.action_size)
    print("Action mask size:", len(action_mask))
    print("Action mask dtype:", action_mask.dtype)
    print("All state values finite:", np.all(np.isfinite(state)))

    assert len(state) == state_builder.state_size
    assert len(action_mask) == state_builder.action_size
    assert action_mask.dtype == np.bool_
    assert np.all(np.isfinite(state))

    print("\nChecking standby servers...")

    for vm_id in engine.standby_server_ids:
        action = state_builder.get_action(vm_id)

        print(
            f"VM {vm_id} | "
            f"Active: {servers[vm_id].is_active} | "
            f"Action allowed: {action_mask[action]}"
        )

        assert not action_mask[action]

    print("\nChecking action mapping...")

    for action in range(state_builder.action_size):
        vm_id = state_builder.get_server_id(action)
        reverse_action = state_builder.get_action(vm_id)

        assert action == reverse_action

    print("Action mapping is correct.")

    print("\nAll DQN state builder tests passed.")


if __name__ == "__main__":
    main()
