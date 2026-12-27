import pytest
import torch

from backend.src.temperature_model import TemperatureNetwork


def test_model_returns_one_temperature_per_coordinate_row():
    model = TemperatureNetwork(hidden_width=16, hidden_layers=2)
    coordinates = torch.rand(10, 4)
    predictions = model(coordinates)
    assert predictions.shape == (10, 1)


def test_model_supports_single_coordinate():
    model = TemperatureNetwork()
    coordinates = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    assert model(coordinates).shape == (1, 1)


def test_model_rejects_wrong_number_of_inputs():
    model = TemperatureNetwork()
    with pytest.raises(ValueError):
        model(torch.rand(5, 3))
