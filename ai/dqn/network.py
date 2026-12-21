
import torch
import torch.nn as nn


class DQNNetwork(nn.Module):
    def __init__(
        self,
        state_size,
        action_size,
        hidden_size_1=256,
        hidden_size_2=128
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size_1),
            nn.ReLU(),

            nn.Linear(hidden_size_1, hidden_size_2),
            nn.ReLU(),

            nn.Linear(hidden_size_2, action_size)
        )

    def forward(self, state):
        return self.network(state)
