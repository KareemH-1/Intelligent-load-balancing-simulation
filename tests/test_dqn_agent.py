
import numpy as np
import torch

from ai.dqn.agent import DQNAgent
from ai.dqn.replay_buffer import ReplayBuffer


def main():
    state_size = 259
    action_size = 23

    print("Initializing replay buffer...")

    replay_buffer = ReplayBuffer(capacity=1000)

    print("Initializing DQN agent...")

    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        replay_buffer=replay_buffer,
        batch_size=32,
        target_update_frequency=2
    )

    print("Device:", agent.device)

    print("\nTesting action selection...")

    state = np.random.rand(state_size).astype(np.float32)

    action_mask = np.zeros(action_size, dtype=np.bool_)
    action_mask[2] = True
    action_mask[5] = True
    action_mask[10] = True

    agent.epsilon = 1.0

    for index in range(20):
        action = agent.select_action(state, action_mask)

        assert action in [2, 5, 10]

    print("All selected actions were eligible.")

    print("\nTesting empty action mask...")

    empty_mask = np.zeros(action_size, dtype=np.bool_)

    action = agent.select_action(state, empty_mask)

    assert action is None

    print("Agent correctly returned None.")

    print("\nAdding training experiences...")

    for index in range(100):
        current_state = np.random.rand(
            state_size
        ).astype(np.float32)

        next_state = np.random.rand(
            state_size
        ).astype(np.float32)

        next_mask = np.ones(
            action_size,
            dtype=np.bool_
        )

        selected_action = index % action_size
        reward = float(np.random.uniform(-1, 1))
        done = index % 10 == 0

        agent.remember(
            state=current_state,
            action=selected_action,
            reward=reward,
            next_state=next_state,
            done=done,
            next_action_mask=next_mask
        )

    print("Stored experiences:", len(replay_buffer))

    print("\nTesting learning...")

    first_loss = agent.learn()

    assert first_loss is not None
    assert np.isfinite(first_loss)

    print("First training loss:", first_loss)

    second_loss = agent.learn()

    assert second_loss is not None
    assert np.isfinite(second_loss)

    print("Second training loss:", second_loss)

    print("Learning steps:", agent.learning_steps)

    assert agent.learning_steps == 2

    print("\nChecking target network synchronization...")

    for policy_parameter, target_parameter in zip(
        agent.policy_network.parameters(),
        agent.target_network.parameters()
    ):
        assert torch.equal(
            policy_parameter,
            target_parameter
        )

    print("Target network synchronized successfully.")

    print("\nAll DQN agent tests passed.")


if __name__ == "__main__":
    main()
