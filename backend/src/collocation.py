"""Generate reproducible 3-D space-time collocation points."""

import torch


def generate_collocation_points(n_points=10000, seed=42, device="cpu"):
    """Sample x,y,z,t uniformly in [0,1]; points require no sensor labels."""
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    points = torch.rand((n_points, 4), generator=generator, dtype=torch.float32)
    return points.to(device)


def generate_boundary_points(n_points=1000, seed=43, device="cpu"):
    """Sample points on the six spatial faces of the unit-cube prototype domain."""
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    points = torch.rand((n_points, 4), generator=generator)
    faces = torch.randint(0, 6, (n_points,), generator=generator)
    for face, axis in enumerate((0, 0, 1, 1, 2, 2)):
        mask = faces == face
        points[mask, axis] = float(face % 2)
    return points.to(device)
