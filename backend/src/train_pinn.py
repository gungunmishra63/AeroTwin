"""Train a simple 3-D heat-equation PINN on a unit-cube demonstration domain.

The manufactured solution is used only to define consistent initial and boundary
conditions for this educational prototype. It is not turbine CAD or sensor data.
"""

import argparse
from pathlib import Path

import torch
from torch import nn

from backend.src.collocation import generate_collocation_points, generate_boundary_points
from backend.src.temperature_model import TemperatureNetwork
from backend.src.pinn_physics import physics_loss

ALPHA = 0.01


def analytical_temperature(points, alpha=ALPHA):
    x, y, z, t = points[:, 0:1], points[:, 1:2], points[:, 2:3], points[:, 3:4]
    spatial = torch.sin(torch.pi * x) * torch.sin(torch.pi * y) * torch.sin(torch.pi * z)
    return 300.0 + 20.0 * torch.exp(-3.0 * (torch.pi**2) * alpha * t) * spatial


def train(epochs=1000, n_collocation=5000, output=Path("backend/outputs/pinn_heat.pt")):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemperatureNetwork(hidden_width=64, hidden_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    collocation = generate_collocation_points(n_collocation, device=device)
    boundary = generate_boundary_points(1000, device=device)
    initial = torch.rand((1000, 4), device=device)
    initial[:, 3] = 0.0
    initial_target = analytical_temperature(initial)
    boundary_target = torch.full((len(boundary), 1), 300.0, device=device)

    for epoch in range(epochs):
        optimizer.zero_grad()
        pde = physics_loss(model, collocation, ALPHA)
        boundary_prediction = model(boundary)
        boundary_loss = nn.functional.mse_loss(boundary_prediction, boundary_target)
        initial_prediction = model(initial)
        initial_loss = nn.functional.mse_loss(initial_prediction, initial_target)
        loss = pde + boundary_loss + initial_loss
        loss.backward()
        optimizer.step()

        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(
                f"epoch={epoch + 1}/{epochs} total={loss.item():.6f} "
                f"pde={pde.item():.6f} boundary={boundary_loss.item():.6f} "
                f"initial={initial_loss.item():.6f}"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "alpha": ALPHA, "domain": "[0,1]^3 x [0,1]"},
        output,
    )
    print(f"Saved PINN checkpoint: {output} (device={device})")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--collocation", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=Path("backend/outputs/pinn_heat.pt"))
    args = parser.parse_args()
    train(args.epochs, args.collocation, args.output)
