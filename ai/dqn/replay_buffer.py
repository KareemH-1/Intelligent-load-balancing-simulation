
import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=100000):
        if capacity <= 0:
            raise ValueError("Buffer capacity must be positive.")

        self.capacity = capacity
        self.memory = deque(maxlen=capacity)

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action_mask
    ):
        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        next_action_mask = np.asarray(
            next_action_mask,
            dtype=np.bool_
        )

        if state.ndim != 1 or next_state.ndim != 1:
            raise ValueError("States must be one-dimensional.")

        if state.shape != next_state.shape:
            raise ValueError("State dimensions do not match.")

        if next_action_mask.ndim != 1:
            raise ValueError("Action mask must be one-dimensional.")

        if not np.all(np.isfinite(state)):
            raise ValueError("State contains invalid values.")

        if not np.all(np.isfinite(next_state)):
            raise ValueError("Next state contains invalid values.")

        if not np.isfinite(reward):
            raise ValueError("Reward must be finite.")

        if action < 0:
            raise ValueError("Action cannot be negative.")

        self.memory.append((
            state.copy(),
            int(action),
            float(reward),
            next_state.copy(),
            bool(done),
            next_action_mask.copy()
        ))

    def sample(self, batch_size):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if batch_size > len(self.memory):
            raise ValueError("Not enough experiences in the buffer.")

        experiences = random.sample(
            self.memory,
            batch_size
        )

        states = np.array(
            [experience[0] for experience in experiences],
            dtype=np.float32
        )

        actions = np.array(
            [experience[1] for experience in experiences],
            dtype=np.int64
        )

        rewards = np.array(
            [experience[2] for experience in experiences],
            dtype=np.float32
        )

        next_states = np.array(
            [experience[3] for experience in experiences],
            dtype=np.float32
        )

        dones = np.array(
            [experience[4] for experience in experiences],
            dtype=np.bool_
        )

        next_action_masks = np.array(
            [experience[5] for experience in experiences],
            dtype=np.bool_
        )

        return (
            states,
            actions,
            rewards,
            next_states,
            dones,
            next_action_masks
        )

    def save(self, path, limit=20000):
        """Persist the most recent transitions so training can resume."""
        items = list(self.memory)[-limit:]

        if not items:
            return False

        np.savez_compressed(
            path,
            states=np.array([item[0] for item in items], dtype=np.float16),
            actions=np.array([item[1] for item in items], dtype=np.int64),
            rewards=np.array([item[2] for item in items], dtype=np.float32),
            next_states=np.array(
                [item[3] for item in items], dtype=np.float16
            ),
            dones=np.array([item[4] for item in items], dtype=np.bool_),
            masks=np.array([item[5] for item in items], dtype=np.bool_)
        )

        return True

    def load(self, path):
        with np.load(path) as archive:
            states = archive["states"][:]
            actions = archive["actions"][:]
            rewards = archive["rewards"][:]
            next_states = archive["next_states"][:]
            dones = archive["dones"][:]
            masks = archive["masks"][:]

        self.memory.clear()

        for index in range(len(actions)):
            self.memory.append((
                states[index].astype(np.float32),
                int(actions[index]),
                float(rewards[index]),
                next_states[index].astype(np.float32),
                bool(dones[index]),
                masks[index].astype(np.bool_)
            ))

        return len(self.memory)

    def __len__(self):
        return len(self.memory)
