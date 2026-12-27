"""Inverse PINN prototype for estimating thermal diffusivity from mock sensors.

This is an educational unit-cube heat-equation experiment, not a turbine material
identification tool. Mock observations are generated from a manufactured solution.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from backend.src.collocation import generate_collocation_points
from backend.src.pinn_physics import physics_loss
from backend.src.temperature_model import TemperatureNetwork

TRUE_ALPHA = 0.01


def analytical_temperature(points, alpha=TRUE_ALPHA):
    """Manufactured temperature field used only to create reproducible mock sensors."""
    x, y, z, t = (points[:, i : i + 1] for i in range(4))
    spatial = torch.sin(torch.pi * x) * torch.sin(torch.pi * y) * torch.sin(torch.pi * z)
    return 300.0 + 20.0 * torch.exp(-3.0 * torch.pi**2 * alpha * t) * spatial


def generate_mock_sensor_data(n_sensors=256, seed=123, alpha=TRUE_ALPHA, noise_std=0.0):
    """Return coordinate and temperature tensors; coordinates are [x,y,z,t]."""
    if n_sensors <= 0:
        raise ValueError("n_sensors must be positive")
    if noise_std < 0:
        raise ValueError("noise_std cannot be negative")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    points = torch.rand((n_sensors, 4), generator=generator)
    # Avoid using only the initial state: inverse information comes from t > 0.
    points[:, 3] = 0.05 + 0.95 * points[:, 3]
    targets = analytical_temperature(points, alpha)
    if noise_std:
        targets = targets + noise_std * torch.randn(targets.shape, generator=generator)
    return points, targets


def positive_diffusivity(raw_alpha):
    """Map an unconstrained trainable scalar to a positive diffusivity."""
    return F.softplus(raw_alpha)


def inverse_physics_loss(model, collocation_points, raw_alpha):
    """Evaluate PDE residual loss with a trainable positive diffusivity."""
    alpha = positive_diffusivity(raw_alpha)
    return physics_loss(model, collocation_points, alpha), alpha


def train_inverse(
    epochs=500,
    n_sensors=256,
    n_collocation=512,
    output=Path("backend/outputs/inverse_pinn.pt"),
    noise_std=0.0,
):
    """Fit a PINN and estimate diffusivity from synthetic sensor observations."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemperatureNetwork(hidden_width=64, hidden_layers=4).to(device)
    initial_alpha = torch.tensor(0.02, device=device)
    raw_alpha = torch.nn.Parameter(torch.log(torch.expm1(initial_alpha)))
    optimizer = torch.optim.Adam(
        list(model.parameters()) + [raw_alpha], lr=1e-3
    )

    sensor_x, sensor_y = generate_mock_sensor_data(
        n_sensors=n_sensors, noise_std=noise_std
    )
    sensor_x, sensor_y = sensor_x.to(device), sensor_y.to(device)
    collocation = generate_collocation_points(n_collocation, device=device)

    for epoch in range(epochs):
        optimizer.zero_grad()
        predicted = model(sensor_x)
        data_loss = F.mse_loss(predicted, sensor_y)
        pde_loss, alpha = inverse_physics_loss(model, collocation, raw_alpha)
        loss = data_loss + pde_loss
        loss.backward()
        optimizer.step()
        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(
                f"epoch={epoch + 1}/{epochs} total={loss.item():.6f} "
                f"sensor={data_loss.item():.6f} pde={pde_loss.item():.6f} "
                f"alpha={alpha.item():.6f}"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "raw_alpha": raw_alpha.detach().cpu(),
            "estimated_alpha": positive_diffusivity(raw_alpha).detach().cpu(),
            "sensor_count": n_sensors,
            "collocation_count": n_collocation,
            "noise_std": noise_std,
            "domain": "[0,1]^3 x [0,1]",
            "data_note": "synthetic manufactured observations; not real turbine sensors",
        },
        output,
    )
    print(f"Saved inverse PINN checkpoint: {output} (device={device})")
    return model, positive_diffusivity(raw_alpha).detach()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--sensors", type=int, default=256)
    parser.add_argument("--collocation", type=int, default=512)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("backend/outputs/inverse_pinn.pt"))
    args = parser.parse_args()
    train_inverse(args.epochs, args.sensors, args.collocation, args.output, args.noise_std)
