import torch

from backend.src.inverse_pinn import (
    generate_mock_sensor_data,
    inverse_physics_loss,
    positive_diffusivity,
)
from backend.src.temperature_model import TemperatureNetwork


def test_mock_sensor_data_is_reproducible_and_in_domain():
    x1, y1 = generate_mock_sensor_data(n_sensors=24, seed=7)
    x2, y2 = generate_mock_sensor_data(n_sensors=24, seed=7)
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)
    assert x1.shape == (24, 4)
    assert y1.shape == (24, 1)
    assert torch.all(x1[:, :3] >= 0) and torch.all(x1[:, :3] <= 1)
    assert torch.all(x1[:, 3] >= 0.05) and torch.all(x1[:, 3] <= 1)


def test_diffusivity_is_positive_and_trainable_through_physics_loss():
    model = TemperatureNetwork(hidden_width=12, hidden_layers=2)
    raw_alpha = torch.nn.Parameter(torch.tensor(-4.0))
    points = torch.rand(12, 4)
    loss, alpha = inverse_physics_loss(model, points, raw_alpha)
    assert alpha.item() > 0
    loss.backward()
    assert raw_alpha.grad is not None
    assert torch.isfinite(raw_alpha.grad)
