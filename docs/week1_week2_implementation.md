# AeroTwin — Week 1 and Week 2 Implementation Record

This record maps repository work to the AeroTwin project brief.

## Week 1 — Mathematical modeling and 3D scaffolding

### Scientific ML
- Defined the transient 3D heat equation and documented its variables in `docs/day2_heat_equation.md`.
- Added `backend/src/temperature_model.py`: a PyTorch fully connected network mapping (x, y, z, t) to temperature T.
- Added a synthetic-data generator and supervised baseline training pipeline for early model/data-flow checks.

### Simulation and UI
- Added a Vite + React application using Three.js.
- Added a procedural turbine-blade-like demo mesh and illustrative vertex-color field.
- Added a time control to inspect the illustrative color field.

### Week 1 limitations
The mesh is procedural, not imported turbine CAD. Its color field is illustrative and is not yet connected to model inference. The synthetic supervised dataset is a pipeline fixture, not real sensor data.

## Week 2 — PINN architecture and collocation points

### Scientific ML
- Added `backend/src/collocation.py` to generate reproducible random space-time collocation points and spatial boundary points.
- Added `backend/src/pinn_physics.py` to use PyTorch autograd for first time derivative and second spatial derivatives.
- Implemented the residual for the simplified 3D heat equation:
  `T_t - alpha * (T_xx + T_yy + T_zz) = 0`.
- Added `backend/src/train_pinn.py` with PDE residual, initial-condition and boundary-condition losses.
- Added `backend/src/deepxde_heat.py` as a DeepXDE formulation of the same prototype PDE.
- Added tests for collocation generation, derivative shapes and differentiable physics loss.

### Week 2 limitations
The prototype uses a unit-cube spatial domain and a constant thermal diffusivity alpha = 0.01. The initial/boundary conditions are manufactured for a controlled demonstration. This is not a validated turbine material model. The simplified heat equation is not the full Navier–Stokes/thermodynamic model described in the project use case.

## Local setup and verification

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest backend/tests -q
```

Generate the optional supervised baseline dataset and train its model:

```bash
python -m backend.src.generate_data --samples 2000
python -m backend.src.train_model --epochs 300
```

Train the custom PyTorch PINN prototype:

```bash
python -m backend.src.train_pinn --epochs 1000 --collocation 5000
```

Run the DeepXDE version (after installing requirements):

```bash
python -m backend.src.deepxde_heat
```

Run the dashboard:

```bash
cd frontend
npm install
npm run dev
```

## Verification status

Code and documentation have been committed to GitHub. These commands still need to be executed in a local environment. Until then, tests are authored but not confirmed passing; model training, equation-compliance audit, browser rendering and visual inspection are not claimed as verified.

## Next validation tasks
1. Run the Python tests and fix any environment/API issues.
2. Run both training paths and retain loss logs/checkpoints.
3. Evaluate PDE residual on unseen collocation points.
4. Replace the procedural mesh with a turbine CAD-derived mesh.
5. Connect trained PINN predictions to mesh vertex colors.
6. Validate material properties, geometry and boundary conditions with a domain expert before making engineering claims.
