"""Physics-informed residual using PyTorch automatic differentiation."""

import torch


def derivatives_and_residual(model, coordinates, alpha=0.01):
    """Compute T_t and the 3-D heat-equation residual for coordinates [x,y,z,t]."""
    coordinates = coordinates.detach().clone().requires_grad_(True)
    temperature = model(coordinates)
    grad = torch.autograd.grad(
        temperature,
        coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]

    dT_dx = grad[:, 0:1]
    dT_dy = grad[:, 1:2]
    dT_dz = grad[:, 2:3]
    dT_dt = grad[:, 3:4]

    d2T_dx2 = torch.autograd.grad(
        dT_dx, coordinates, torch.ones_like(dT_dx), create_graph=True
    )[0][:, 0:1]
    d2T_dy2 = torch.autograd.grad(
        dT_dy, coordinates, torch.ones_like(dT_dy), create_graph=True
    )[0][:, 1:2]
    d2T_dz2 = torch.autograd.grad(
        dT_dz, coordinates, torch.ones_like(dT_dz), create_graph=True
    )[0][:, 2:3]

    residual = dT_dt - alpha * (d2T_dx2 + d2T_dy2 + d2T_dz2)
    return temperature, residual


def physics_loss(model, collocation_points, alpha=0.01):
    _, residual = derivatives_and_residual(model, collocation_points, alpha)
    return torch.mean(residual**2)
