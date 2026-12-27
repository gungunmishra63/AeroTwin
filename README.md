# AeroTwin — Physics-Informed Neural Network Digital Twin

AeroTwin is an educational prototype exploring physics-informed temperature prediction for a turbine-blade-like geometry.

## Current implementation

- PyTorch temperature network mapping (x, y, z, t) to T.
- Synthetic data generator and supervised baseline training script.
- 3D transient heat-equation residual using PyTorch autograd.
- Reproducible space-time collocation and boundary point generators.
- PINN training loop with PDE, initial-condition and boundary-condition losses.
- Optional DeepXDE formulation of the heat-equation problem.
- React + Three.js dashboard scaffold with a procedural blade-like mesh and illustrative scalar colors.

## Technology

Python, NumPy, pandas, PyTorch, DeepXDE, pytest, React, Vite and Three.js.

## Run the backend

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest backend/tests -q
python -m backend.src.generate_data --samples 2000
python -m backend.src.train_model --epochs 300
python -m backend.src.train_pinn --epochs 1000 --collocation 5000
```

## Run the dashboard

```bash
cd frontend
npm install
npm run dev
```

## Scientific scope and limitations

This is an educational prototype using a simplified 3D heat equation on a unit cube with constant thermal diffusivity. The initial and boundary conditions are manufactured for demonstration. The frontend mesh and colors are illustrative and are not yet connected to real turbine CAD or trained PINN output. No real turbine sensor data, validated material properties, CFD benchmark, or engineering safety claims are included.

See [Week 1 and Week 2 implementation record](docs/week1_week2_implementation.md) for task mapping and validation status.
