
import torch

from ai.dqn.network import DQNNetwork


def main():
    state_size = 259
    action_size = 23

    print("Initializing DQN network...")

    model = DQNNetwork(
        state_size=state_size,
        action_size=action_size
    )

    print("Creating test input...")

    state = torch.randn(1, state_size)

    print("Running forward pass...")

    q_values = model(state)

    print("\nDQN NETWORK RESULTS")
    print("--------------------")

    print("Input shape:", state.shape)
    print("Output shape:", q_values.shape)
    print("Expected output shape:", (1, action_size))
    print("All outputs finite:", torch.isfinite(q_values).all().item())

    assert q_values.shape == (1, action_size)
    assert torch.isfinite(q_values).all()

    print("\nTesting batch input...")

    batch = torch.randn(32, state_size)
    batch_output = model(batch)

    print("Batch input shape:", batch.shape)
    print("Batch output shape:", batch_output.shape)

    assert batch_output.shape == (32, action_size)

    print("\nAll DQN network tests passed.")


if __name__ == "__main__":
    main()
