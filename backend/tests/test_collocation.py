import torch

from backend.src.collocation import generate_collocation_points, generate_boundary_points


def test_collocation_shape_and_bounds():
    points = generate_collocation_points(250, seed=5)
    assert points.shape == (250, 4)
    assert torch.all(points >= 0.0) and torch.all(points <= 1.0)


def test_collocation_is_reproducible():
    first = generate_collocation_points(20, seed=10)
    second = generate_collocation_points(20, seed=10)
    assert torch.equal(first, second)


def test_boundary_points_have_at_least_one_boundary_coordinate():
    points = generate_boundary_points(300, seed=11)
    on_face = torch.isclose(points[:, :3], torch.zeros_like(points[:, :3])) | torch.isclose(
        points[:, :3], torch.ones_like(points[:, :3])
    )
    assert torch.all(on_face.any(dim=1))
