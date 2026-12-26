# AeroTwin — Physics-Informed Neural Network Digital Twin

AeroTwin is an educational prototype for predicting heat distribution in an aerospace turbine blade using a Physics-Informed Neural Network (PINN).

## Project objective

Build a pipeline that combines:
- A heat-equation-based mathematical model.
- A PyTorch neural network that predicts temperature from spatial coordinates and time.
- Physics-based loss terms to encourage predictions to satisfy the governing equation.
- A 3D dashboard for visualizing temperature predictions over a turbine-blade mesh.

## Planned technology stack

- Python, NumPy and PyTorch
- DeepXDE (PINN experimentation)
- React and Three.js / Plotly (visualization)

## Development scope

The first implementation will be a small, reproducible 2D heat-equation prototype. The project can then be extended toward 3D geometry and a digital-twin dashboard. Any simulated data will be clearly labelled as synthetic; no real turbine performance or safety claims are made.

## Initial roadmap

### Week 1 — Mathematical model and foundations
1. Define the heat-equation problem and variables.
2. Set up the Python environment and project structure.
3. Implement a basic PyTorch network mapping coordinates and time to temperature.
4. Scaffold the React visualization and render an initial 3D mesh.

### Week 2 — PINN architecture
1. Configure DeepXDE with the PyTorch backend.
2. Generate collocation points in the spatial-temporal domain.
3. Use automatic differentiation to calculate derivatives.
4. Implement a physics residual / loss for the heat equation.
5. Train and test the PINN prototype.

## Repository structure

```text
AeroTwin/
├── backend/
│   ├── src/
│   └── tests/
├── frontend/
├── data/
│   └── README.md
├── notebooks/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Status

Day 1: repository initialization and project documentation.

This repository is under active development. Model outputs are experimental and intended for learning and demonstration.
