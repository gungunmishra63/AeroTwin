# Week 2 Report — AeroTwin

## Objective
Introduce the Physics-Informed Neural Network workflow using DeepXDE, PyTorch automatic differentiation and collocation points.

## Work implemented
1. Added a collocation-point generator for random space-time coordinates and spatial boundary points.
2. Implemented PyTorch autograd calculations for the time derivative and second spatial derivatives of predicted temperature.
3. Defined the simplified 3D heat-equation residual: T_t - alpha(T_xx + T_yy + T_zz).
4. Added a PINN training loop combining PDE residual loss, initial-condition loss and boundary-condition loss.
5. Added an optional DeepXDE TimePDE model using the PyTorch backend.
6. Added tests for collocation-point bounds/reproducibility and differentiable physics-loss outputs.

## Repository outputs
- `backend/src/collocation.py`
- `backend/src/pinn_physics.py`
- `backend/src/train_pinn.py`
- `backend/src/deepxde_heat.py`
- `backend/tests/test_collocation.py`
- `backend/tests/test_pinn_physics.py`

## Outcome and limitations
The PINN implementation and DeepXDE formulation are committed but have not yet been executed locally. The prototype uses a unit-cube domain and constant alpha = 0.01 with manufactured initial/boundary conditions. It is a simplified heat-equation demonstration, not the full Navier–Stokes/thermodynamic turbine model, and no mathematical compliance audit or real engineering validation is claimed.
