"""Optional DeepXDE formulation of the 3-D transient heat equation.

Run with the PyTorch backend after installing DeepXDE. This provides an
independent PDE problem definition; the custom PyTorch PINN is in pinn_physics.py.
"""
import os
os.environ.setdefault("DDE_BACKEND", "pytorch")

import numpy as np
import deepxde as dde


def heat_pde(inputs, temperature):
    grad_t = dde.grad.jacobian(temperature, inputs, i=0, j=3)
    d2x = dde.grad.hessian(temperature, inputs, component=0, i=0, j=0)
    d2y = dde.grad.hessian(temperature, inputs, component=0, i=1, j=1)
    d2z = dde.grad.hessian(temperature, inputs, component=0, i=2, j=2)
    alpha = 0.01
    return grad_t - alpha * (d2x + d2y + d2z)


def build_problem():
    spatial = dde.geometry.Cuboid([0, 0, 0], [1, 1, 1])
    temporal = dde.geometry.TimeDomain(0, 1)
    geometry = dde.geometry.GeometryXTime(spatial, temporal)

    def initial_condition(x):
        return 300.0 + 20.0 * np.sin(np.pi * x[:, 0:1]) * np.sin(
            np.pi * x[:, 1:2]
        ) * np.sin(np.pi * x[:, 2:3])

    def boundary_temperature(x):
        return np.full((len(x), 1), 300.0)

    ic = dde.icbc.IC(geometry, initial_condition, lambda _, on_initial: on_initial)
    boundary = dde.icbc.DirichletBC(
        geometry, boundary_temperature, lambda _, on_boundary: on_boundary
    )
    data = dde.data.TimePDE(
        geometry, heat_pde, [boundary, ic],
        num_domain=5000, num_boundary=1000, num_initial=1000
    )
    net = dde.nn.FNN([4, 64, 64, 64, 1], "tanh", "Glorot normal")
    return dde.Model(data, net)


if __name__ == "__main__":
    model = build_problem()
    model.compile("adam", lr=1e-3)
    model.train(iterations=10000)
    model.save("backend/outputs/deepxde_heat")
