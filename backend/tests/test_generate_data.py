import numpy as np

from backend.src.generate_data import generate_samples, temperature_formula


def test_generated_dataset_has_expected_columns_and_rows():
    data = generate_samples(n_samples=25, seed=7)
    assert list(data.columns) == ["x", "y", "z", "t", "temperature"]
    assert len(data) == 25


def test_generated_coordinates_are_in_unit_interval():
    data = generate_samples(n_samples=100, seed=1)
    for column in ["x", "y", "z", "t"]:
        assert data[column].between(0.0, 1.0).all()


def test_temperature_formula_returns_baseline_at_boundary():
    value = temperature_formula(
        np.array([0.0]), np.array([0.5]), np.array([0.5]), np.array([0.0])
    )
    assert np.allclose(value, np.array([300.0]))
