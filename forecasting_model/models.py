"""Original LSTM and multivariate N-BEATS architectures, with final defaults."""
import torch.nn as nn
from config import HORIZON, MODELS


class LSTMModel(nn.Module):

    def __init__(self, input_size=3, hidden_size=32, num_layers=2, dropout=0.1):

        super().__init__()

        self.input_size = input_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        self.fc = nn.Linear(
            hidden_size,
            HORIZON * input_size
        )

    def forward(self, x):

        _, (hidden, _) = self.lstm(x)

        # Last hidden state of the final layer
        out = hidden[-1]

        out = self.fc(out)

        return out.reshape(
            -1, HORIZON, self.input_size
        )


class NBEATSBlock(nn.Module):

    def __init__(
        self,
        input_size,
        output_size,
        hidden_size,
        num_layers,
        dropout,
        use_backcast=True
    ):

        super().__init__()

        layers = []
        in_features = input_size

        for _ in range(num_layers):

            layers.extend([
                nn.Linear(in_features, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

            in_features = hidden_size

        self.fc = nn.Sequential(*layers)

        self.backcast = (
            nn.Linear(hidden_size, input_size)
            if use_backcast else None
        )

        self.forecast = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        hidden = self.fc(x)

        backcast = (
            self.backcast(hidden)
            if self.backcast is not None
            else None
        )

        forecast = self.forecast(hidden)

        return backcast, forecast


# 2. N-BEATS Model
class NBEATSModel(nn.Module):

    def __init__(self, num_features=3, lookback=12, hidden_size=64, num_blocks=3, num_layers=4, dropout=0.1):

        super().__init__()

        self.num_features = num_features

        self.input_size = lookback * num_features
        self.output_size = HORIZON * num_features

        self.blocks = nn.ModuleList([
            NBEATSBlock(
                input_size=self.input_size,
                output_size=self.output_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                use_backcast=(i < num_blocks - 1)
            )
            for i in range(num_blocks)
        ])

    def forward(self, x):

        # Flatten input history and features.
        residual = x.reshape(x.size(0), -1)

        forecast = x.new_zeros(
            x.size(0), self.output_size
        )

        for block in self.blocks:

            backcast, block_forecast = block(residual)

            if backcast is not None:
                residual = residual - backcast

            forecast = forecast + block_forecast

        # (Batch, 36) -> (Batch, 12, 3)
        return forecast.reshape(
            -1, HORIZON, self.num_features
        )


def build_model(name):
    cfg = MODELS[name]
    if name == 'lstm':
        model = LSTMModel(hidden_size=cfg['hidden_size'], num_layers=cfg['layers'], dropout=cfg['dropout'])
    else:
        model = NBEATSModel(lookback=cfg['lookback'], hidden_size=cfg['hidden_size'], num_blocks=cfg['blocks'], num_layers=cfg['fc_layers'], dropout=cfg['dropout'])
    assert sum(p.numel() for p in model.parameters()) == cfg['parameters']
    return model
