import torch

from backend.src.temperature_model import TemperatureNetwork
from backend.src.pinn_physics import derivatives_and_residual, physics_loss


def test_autograd_residual_has_one_value_per_point():
    model = TemperatureNetwork(hidden_width=12, hidden_layers=2)
    points = torch.rand(16, 4)
    temperature, residual = derivatives_and_residual(model, points, alpha=0.01)
    assert temperature.shape == (16, 1)
    assert residual.shape == (16, 1)
    assert torch.isfinite(residual).all()


def test_physics_loss_is_finite_and_differentiable():
    model = TemperatureNetwork(hidden_width=12, hidden_layers=2)
    points = torch.rand(20, 4)
    loss = physics_loss(model, points)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
