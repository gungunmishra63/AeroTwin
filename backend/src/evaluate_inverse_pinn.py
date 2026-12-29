"""Evaluate an inverse-PINN checkpoint on held-out synthetic sensor points.

The reference diffusivity is known because this prototype uses manufactured data.
This script is an educational validation utility, not an engineering validation.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from backend.src.inverse_pinn import TRUE_ALPHA, generate_mock_sensor_data
from backend.src.temperature_model import TemperatureNetwork


def regression_metrics(prediction, target):
    """Return scalar MAE and RMSE for equally shaped tensors."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    error = prediction.detach() - target.detach()
    return {
        "mae": torch.mean(torch.abs(error)).item(),
        "rmse": torch.sqrt(torch.mean(error**2)).item(),
        "mse": F.mse_loss(prediction.detach(), target.detach()).item(),
    }


def evaluate_checkpoint(checkpoint_path, n_sensors=512, seed=999, device=None):
    """Load a saved inverse model and evaluate it on deterministic held-out sensors."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = TemperatureNetwork(hidden_width=64, hidden_layers=4).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    points, target = generate_mock_sensor_data(n_sensors=n_sensors, seed=seed)
    points, target = points.to(device), target.to(device)
    with torch.no_grad():
        prediction = model(points)
    metrics = regression_metrics(prediction, target)
    estimated_alpha = float(checkpoint["estimated_alpha"].item())
    metrics.update({
        "estimated_alpha": estimated_alpha,
        "reference_alpha": TRUE_ALPHA,
        "absolute_alpha_error": abs(estimated_alpha - TRUE_ALPHA),
        "held_out_sensor_count": n_sensors,
        "device": str(device),
        "data_note": "held-out synthetic manufactured observations; not real turbine sensor data",
    })
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("backend/outputs/inverse_pinn.pt"))
    parser.add_argument("--sensors", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("backend/outputs/inverse_evaluation.json"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()
    results = evaluate_checkpoint(args.checkpoint, args.sensors, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
