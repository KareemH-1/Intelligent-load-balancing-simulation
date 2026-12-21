
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ai.dqn.network import DQNNetwork


class DQNAgent:
    def __init__(
        self,
        state_size,
        action_size,
        replay_buffer,
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        target_update_frequency=1000
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.replay_buffer = replay_buffer

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.policy_network = DQNNetwork(
            state_size,
            action_size
        ).to(self.device)

        self.target_network = DQNNetwork(
            state_size,
            action_size
        ).to(self.device)

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()
        self.training_enabled = True
        self.learning_steps = 0
        self.loss_history = []

    def select_action(self, state, action_mask):
        state = np.asarray(state, dtype=np.float32)
        action_mask = np.asarray(action_mask, dtype=np.bool_)

        if state.shape != (self.state_size,):
            raise ValueError("Invalid state dimensions.")

        if action_mask.shape != (self.action_size,):
            raise ValueError("Invalid action mask dimensions.")

        if not np.all(np.isfinite(state)):
            raise ValueError("State contains invalid values.")

        valid_actions = np.flatnonzero(action_mask)

        if len(valid_actions) == 0:
            return None

        if random.random() < self.epsilon:
            action = int(random.choice(valid_actions))
        else:
            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=self.device
            ).unsqueeze(0)

            self.policy_network.eval()

            with torch.no_grad():
                q_values = self.policy_network(state_tensor)

                action_mask_tensor = torch.as_tensor(
                    action_mask,
                    dtype=torch.bool,
                    device=self.device
                ).unsqueeze(0)

                q_values = q_values.masked_fill(
                    ~action_mask_tensor,
                    float("-inf")
                )

                action = int(torch.argmax(q_values, dim=1).item())

            self.policy_network.train()

        if self.training_enabled:
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay
            )

        return action

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action_mask
    ):
        if action < 0 or action >= self.action_size:
            raise ValueError("Invalid action.")

        self.replay_buffer.add(
            state,
            action,
            reward,
            next_state,
            done,
            next_action_mask
        )

    def learn(self):
        if not self.training_enabled:
            return None
        
        if len(self.replay_buffer) < self.batch_size:
            return None

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            next_action_masks
        ) = self.replay_buffer.sample(self.batch_size)

        states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.as_tensor(
            next_states,
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.as_tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        next_action_masks = torch.as_tensor(
            next_action_masks,
            dtype=torch.bool,
            device=self.device
        )

        current_q_values = self.policy_network(states)

        current_q_values = current_q_values.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_network(next_states)

            next_q_values = next_q_values.masked_fill(
                ~next_action_masks,
                float("-inf")
            )

            max_next_q_values = next_q_values.max(dim=1).values

            no_valid_actions = ~next_action_masks.any(dim=1)

            max_next_q_values[no_valid_actions] = 0.0

            target_q_values = (
                rewards
                + self.gamma * (1.0 - dones) * max_next_q_values
            )

        loss = self.loss_function(
            current_q_values,
            target_q_values
        )

        loss_value = loss.item()
        self.loss_history.append(loss_value)
        
        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        self.learning_steps += 1

        if self.learning_steps % self.target_update_frequency == 0:
            self.update_target_network()

        return loss_value

    def update_target_network(self):
        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )
