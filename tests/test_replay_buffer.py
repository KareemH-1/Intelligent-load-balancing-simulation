
import numpy as np

from ai.dqn.replay_buffer import ReplayBuffer


def main():
    state_size = 259
    action_size = 23

    print("Initializing replay buffer...")

    buffer = ReplayBuffer(capacity=100)

    print("Adding test experiences...")

    for index in range(50):
        state = np.random.rand(state_size).astype(np.float32)
        next_state = np.random.rand(state_size).astype(np.float32)

        action_mask = np.ones(action_size, dtype=np.bool_)

        action = index % action_size
        reward = float(index) / 10
        done = index % 10 == 0

        buffer.add(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            next_action_mask=action_mask
        )

    print("\nREPLAY BUFFER RESULTS")
    print("---------------------")

    print("Stored experiences:", len(buffer))
    assert len(buffer) == 50

    print("\nSampling a batch of 32...")

    batch = buffer.sample(32)

    states, actions, rewards, next_states, dones, masks = batch

    print("States shape:", states.shape)
    print("Actions shape:", actions.shape)
    print("Rewards shape:", rewards.shape)
    print("Next states shape:", next_states.shape)
    print("Dones shape:", dones.shape)
    print("Next action masks shape:", masks.shape)

    assert states.shape == (32, state_size)
    assert actions.shape == (32,)
    assert rewards.shape == (32,)
    assert next_states.shape == (32, state_size)
    assert dones.shape == (32,)
    assert masks.shape == (32, action_size)

    assert states.dtype == np.float32
    assert actions.dtype == np.int64
    assert rewards.dtype == np.float32
    assert dones.dtype == np.bool_
    assert masks.dtype == np.bool_

    print("\nTesting capacity limit...")

    small_buffer = ReplayBuffer(capacity=3)

    for index in range(5):
        small_buffer.add(
            state=np.zeros(state_size, dtype=np.float32),
            action=0,
            reward=float(index),
            next_state=np.ones(state_size, dtype=np.float32),
            done=False,
            next_action_mask=np.ones(action_size, dtype=np.bool_)
        )

    print("Capacity:", small_buffer.capacity)
    print("Stored experiences:", len(small_buffer))

    assert len(small_buffer) == 3

    print("\nAll replay buffer tests passed.")


if __name__ == "__main__":
    main()
