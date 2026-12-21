
import torch
import torch.nn as nn


class GRUForecaster(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, output_size=2):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, inputs):
        gru_output, hidden_state = self.gru(inputs)

        last_output = gru_output[:, -1, :]

        predictions = self.output_layer(last_output)

        return predictions
