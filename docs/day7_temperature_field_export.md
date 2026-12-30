# Day 7 — PINN temperature-field export

## Objective
Create a stable JSON contract between the PyTorch PINN and the React/Three.js dashboard.

## Implemented
- Added a regular 3D unit-cube sampling grid at a selected normalized time.
- Added checkpoint loading and batched inference with gradients disabled.
- Exported coordinates and predicted temperature values to JSON.
- Added schema metadata, units, resolution, time, diffusivity, and an explicit demo-scope warning.
- Added tests for grid bounds, input validation, and payload structure.

## Run in an environment with the project dependencies
```bash
python -m backend.src.export_temperature_field --checkpoint backend/outputs/pinn_heat.pt --output frontend/public/data/temperature-field.json --resolution 8 --time 0.5
```

The checkpoint must first be created by training. The JSON exporter does not train a model.

## Limitations
The exporter samples the simplified unit-cube heat-equation model. It does not create turbine CAD coordinates, real sensor measurements, CFD validation, or a physically validated turbine temperature field. The current dashboard is not yet wired to consume this JSON; this task establishes and tests the data contract only.
