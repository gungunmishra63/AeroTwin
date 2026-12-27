# Day 3 — PyTorch Neural Network Foundation

## Goal
Create a baseline neural network that accepts a point in space and time and predicts its temperature.

## Input and output
- Input: four values in this order: x, y, z, t.
- Output: one predicted temperature value T.

For a batch of N points, the input tensor has shape (N, 4) and the output has shape (N, 1).

## Network structure
The baseline model uses:
- Input layer: 4 features (x, y, z, t)
- Hidden layers: fully connected Linear layers
- Activation: Tanh
- Output layer: 1 value (predicted temperature)

## Why this is only a baseline
This network is not yet physics-informed. The heat-equation residual and automatic differentiation will be connected in the next implementation stages. No real turbine data or validated material parameters are included yet.

## Files added
- backend/src/temperature_model.py
- backend/tests/test_temperature_model.py

## Local verification
From the repository root, install dependencies and run:
```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest backend/tests -q
```

Tests are provided in the repository but must be run in a local Python environment before reporting them as passed.
