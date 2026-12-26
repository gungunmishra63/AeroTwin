# Day 2 — Heat Equation Basics

## Project goal
AeroTwin aims to predict temperature distribution in a turbine blade over space and time.

## 1. What is heat transfer?
Heat moves from a hotter region to a colder region. A turbine blade can have different temperatures at different positions.

## 2. Variables used by the model
- x, y, z: position (coordinates) inside or on the blade
- t: time
- T(x, y, z, t): temperature at that position and time

The neural network will eventually take (x, y, z, t) as input and predict T.

## 3. Heat equation
A common 3D heat equation is:

rho * cp * (dT/dt) = k * (d2T/dx2 + d2T/dy2 + d2T/dz2) + Q

Where:
- rho = material density
- cp = specific heat capacity
- k = thermal conductivity
- Q = internal heat generated per unit volume
- dT/dt = how temperature changes with time
- second spatial derivatives = how temperature curves across space

If there is no internal heat source (Q = 0), the equation becomes:

dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

where alpha = k / (rho * cp), called thermal diffusivity.

## 4. Why this matters for a PINN
A normal neural network learns from example data. A Physics-Informed Neural Network (PINN) is also penalized when its prediction does not satisfy the heat equation.

Later, PyTorch automatic differentiation will calculate the derivatives of predicted T. These derivatives are used to calculate the equation residual.

## 5. Today's learning checklist
- [ ] Understand what x, y, z and t represent.
- [ ] Understand that T is the predicted temperature.
- [ ] Identify rho, cp, k and Q in the equation.
- [ ] Explain why the heat equation is a physics rule for the model.

## Scope note
This is the heat-equation foundation for the project. It is not yet a trained PINN, turbine simulation, or validated engineering model. Material properties, geometry, boundary conditions and realistic operating conditions must be defined before a physically meaningful simulation can be claimed.
