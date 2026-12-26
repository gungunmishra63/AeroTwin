"""Heat-equation utilities for the AeroTwin PINN project.

This module defines the 3D transient heat-equation residual.
It does not yet train a model or calculate derivatives; those are added
in the PINN/autograd implementation stage.
"""

import torch


def heat_equation_residual(
    dT_dt: torch.Tensor,
    d2T_dx2: torch.Tensor,
    d2T_dy2: torch.Tensor,
    d2T_dz2: torch.Tensor,
    density: float,
    specific_heat: float,
    conductivity: float,
    heat_source: float = 0.0,
) -> torch.Tensor:
    """Return the residual of rho*cp*dT/dt = k*laplacian(T) + Q.

    A physically exact solution has a residual close to zero.
    All derivative inputs should have compatible tensor shapes.
    """
    time_term = density * specific_heat * dT_dt
    spatial_term = conductivity * (
        d2T_dx2 + d2T_dy2 + d2T_dz2
    ) + heat_source
    return time_term - spatial_term
