"""Train the baseline temperature network on synthetic demonstration data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.src.temperature_model import TemperatureNetwork


def train(data_path: Path, output_path: Path, epochs: int = 300, batch_size: int = 64):
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")

    frame = pd.read_csv(data_path)
    required = ["x", "y", "z", "t", "temperature"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if frame.empty:
        raise ValueError("Dataset must contain at least one row")

    torch.manual_seed(42)
    values = frame[required].to_numpy(dtype=np.float32)
    x = torch.from_numpy(values[:, :4])
    y = torch.from_numpy(values[:, 4:5])

    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = TemperatureNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = loss_function(predictions, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{epochs} - mse: {total_loss / len(dataset):.6f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved model weights to {output_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_temperature.csv"))
    parser.add_argument("--output", type=Path, default=Path("backend/outputs/temperature_model.pt"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    train(args.data, args.output, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
