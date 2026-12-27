"""PyTorch baseline network for AeroTwin temperature prediction."""

import torch
from torch import nn


class TemperatureNetwork(nn.Module):
    """Map spatial coordinates and time (x, y, z, t) to temperature T."""

    def __init__(self, hidden_width: int = 32, hidden_layers: int = 3) -> None:
        super().__init__()
        if hidden_width <= 0:
            raise ValueError("hidden_width must be positive")
        if hidden_layers <= 0:
            raise ValueError("hidden_layers must be positive")

        layers = [nn.Linear(4, hidden_width), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_width, hidden_width), nn.Tanh()])
        layers.append(nn.Linear(hidden_width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Return predicted temperature for a batch shaped (N, 4)."""
        if coordinates.ndim != 2 or coordinates.shape[1] != 4:
            raise ValueError("coordinates must have shape (N, 4): x, y, z, t")
        return self.network(coordinates)
