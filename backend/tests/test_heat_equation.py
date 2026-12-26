import torch

from backend.src.heat_equation import heat_equation_residual


def test_zero_residual_when_both_sides_match():
    # rho*cp*dT/dt = 2*3*4 = 24
    # k*laplacian(T) + Q = 2*(3+4+5) = 24
    residual = heat_equation_residual(
        dT_dt=torch.tensor([4.0]),
        d2T_dx2=torch.tensor([3.0]),
        d2T_dy2=torch.tensor([4.0]),
        d2T_dz2=torch.tensor([5.0]),
        density=2.0,
        specific_heat=3.0,
        conductivity=2.0,
        heat_source=0.0,
    )
    assert torch.allclose(residual, torch.tensor([0.0]))


def test_nonzero_residual_when_equation_does_not_balance():
    residual = heat_equation_residual(
        dT_dt=torch.tensor([1.0]),
        d2T_dx2=torch.tensor([0.0]),
        d2T_dy2=torch.tensor([0.0]),
        d2T_dz2=torch.tensor([0.0]),
        density=2.0,
        specific_heat=3.0,
        conductivity=1.0,
    )
    assert torch.allclose(residual, torch.tensor([6.0]))
