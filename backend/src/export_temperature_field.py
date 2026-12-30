"""Export a trained heat PINN to a frontend-friendly JSON temperature field.

The exported values are model predictions on the unit-cube demo domain. They are
not measured turbine temperatures or validated CFD results.
"""
import argparse
import json
from pathlib import Path

import torch

from backend.src.temperature_model import TemperatureNetwork


def make_grid(resolution=8, time_value=0.0, device="cpu"):
    if resolution < 2:
        raise ValueError("resolution must be at least 2")
    if not 0.0 <= time_value <= 1.0:
        raise ValueError("time_value must be between 0 and 1")
    axis = torch.linspace(0.0, 1.0, resolution, device=device)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    t = torch.full_like(x, float(time_value))
    return torch.stack((x, y, z, t), dim=-1).reshape(-1, 4)


def predict_temperature_field(model, resolution=8, time_value=0.0, device="cpu"):
    points = make_grid(resolution, time_value, device)
    model.eval()
    with torch.no_grad():
        temperatures = model(points).reshape(-1).cpu().tolist()
    coordinates = points[:, :3].cpu().tolist()
    return {
        "schema_version": "1.0",
        "domain": {"type": "unit_cube", "bounds": [[0, 1], [0, 1], [0, 1]]},
        "time": float(time_value),
        "resolution": int(resolution),
        "units": {"temperature": "K", "coordinates": "normalized"},
        "source": "trained_pinn_checkpoint",
        "validation_note": "Demo heat-equation PINN output; not real turbine or sensor data.",
        "points": [
            {"x": xyz[0], "y": xyz[1], "z": xyz[2], "temperature": temp}
            for xyz, temp in zip(coordinates, temperatures)
        ],
    }


def export_checkpoint(checkpoint_path, output_path, resolution=8, time_value=0.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = TemperatureNetwork(hidden_width=64, hidden_layers=4).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    payload = predict_temperature_field(model, resolution, time_value, device)
    payload["alpha"] = float(checkpoint.get("alpha", 0.01))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(payload['points'])} predictions to {output_path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("backend/outputs/pinn_heat.pt"))
    parser.add_argument("--output", type=Path, default=Path("frontend/public/data/temperature-field.json"))
    parser.add_argument("--resolution", type=int, default=8)
    parser.add_argument("--time", type=float, default=0.0)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output, args.resolution, args.time)
