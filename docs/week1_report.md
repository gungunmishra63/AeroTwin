# Week 1 Report — AeroTwin

## Objective
Establish the mathematical and software foundations for a temperature-prediction digital-twin prototype.

## Work implemented
1. Documented the transient 3D heat equation and the roles of x, y, z, t, temperature, thermal diffusivity and heat-source terms.
2. Implemented a PyTorch fully connected network that maps four inputs (x, y, z, t) to one temperature output.
3. Added a reproducible synthetic temperature-data generator and a supervised baseline training script for checking the data/model pipeline.
4. Scaffolded a React + Vite frontend and integrated Three.js.
5. Created a procedural turbine-blade-like mesh with an illustrative vertex-color temperature-style field and a time control.

## Repository outputs
- `backend/src/temperature_model.py`
- `backend/src/generate_data.py`
- `backend/src/train_model.py`
- `frontend/src/App.jsx`
- `frontend/src/style.css`
- `docs/day2_heat_equation.md`

## Outcome and limitations
The mathematical and software scaffolding is committed. The mesh is procedural, not imported CAD, and its colors are illustrative rather than outputs from a trained PINN. The synthetic data is not real turbine sensor data. Local tests, model training and browser rendering still require execution and verification.
