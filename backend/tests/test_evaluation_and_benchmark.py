import pytest
import torch

from backend.src.evaluate_inverse_pinn import regression_metrics
from backend.src.benchmark_inference import benchmark_forward


def test_regression_metrics_are_correct():
    prediction = torch.tensor([[2.0], [4.0]])
    target = torch.tensor([[1.0], [2.0]])
    metrics = regression_metrics(prediction, target)
    assert metrics["mae"] == pytest.approx(1.5)
    assert metrics["mse"] == pytest.approx(2.5)
    assert metrics["rmse"] == pytest.approx(2.5 ** 0.5)


def test_regression_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError):
        regression_metrics(torch.zeros(2, 1), torch.zeros(3, 1))


def test_cpu_inference_benchmark_returns_positive_latency():
    result = benchmark_forward(batch_size=8, warmup=1, iterations=2, device="cpu")
    assert result["device"] == "cpu"
    assert result["batch_size"] == 8
    assert result["mean_latency_ms"] > 0
    assert result["throughput_samples_per_second"] > 0
