import torch
import pytest

from backend.src.temperature_model import TemperatureNetwork
from backend.src.export_temperature_field import make_grid, predict_temperature_field


def test_make_grid_has_expected_shape_and_bounds():
    points = make_grid(resolution=3, time_value=0.4)
    assert points.shape == (27, 4)
    assert torch.all(points[:, :3] >= 0)
    assert torch.all(points[:, :3] <= 1)
    assert torch.allclose(points[:, 3], torch.full((27,), 0.4))


def test_make_grid_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        make_grid(resolution=1)
    with pytest.raises(ValueError):
        make_grid(time_value=1.1)


def test_prediction_payload_is_frontend_friendly():
    torch.manual_seed(7)
    model = TemperatureNetwork(hidden_width=16, hidden_layers=2)
    payload = predict_temperature_field(model, resolution=2, time_value=0.25)
    assert payload["schema_version"] == "1.0"
    assert payload["units"]["temperature"] == "K"
    assert len(payload["points"]) == 8
    assert set(payload["points"][0]) == {"x", "y", "z", "temperature"}
