import math

import pytest
import torch

from experiments.lejepa_pretrain import PaperLeJEPA
from lejepa.multivariate import SlicingUnivariateTest
from lejepa.univariate import EppsPulley


def reference_sigreg(
    projected: torch.Tensor,
    *,
    num_slices: int,
    t_max: float,
    n_points: int,
    seed: int,
) -> torch.Tensor:
    """Direct MINIMAL.md half-interval Epps--Pulley calculation."""
    generator = torch.Generator(device=projected.device).manual_seed(seed)
    directions = torch.randn(
        projected.shape[-1],
        num_slices,
        generator=generator,
        device=projected.device,
        dtype=projected.dtype,
    )
    directions = directions / directions.norm(p=2, dim=0)

    t = torch.linspace(
        0.0,
        t_max,
        n_points,
        device=projected.device,
        dtype=projected.dtype,
    )
    dt = t_max / (n_points - 1)
    weights = torch.full_like(t, 2.0 * dt)
    weights[[0, -1]] = dt
    normal_cf = torch.exp(-0.5 * t.square())

    projected_t = (projected @ directions).unsqueeze(-1) * t
    error = (
        (projected_t.cos().mean(-3) - normal_cf).square()
        + projected_t.sin().mean(-3).square()
    )
    per_view_per_slice = (error @ (weights * normal_cf)) * projected.shape[-2]
    return per_view_per_slice.mean()


def reference_loss(
    projected: torch.Tensor,
    *,
    n_global: int,
    lamb: float,
    num_slices: int,
    t_max: float,
    n_points: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    centers = projected[:n_global].mean(0)
    invariance = (centers.unsqueeze(0) - projected).square().mean()
    sigreg = reference_sigreg(
        projected,
        num_slices=num_slices,
        t_max=t_max,
        n_points=n_points,
        seed=0,
    )
    total = (1.0 - lamb) * invariance + lamb * sigreg
    return total, invariance, sigreg


def test_paper_loss_value_and_gradient_match_minimal_equations() -> None:
    num_slices = 5
    t_max = 3.0
    n_points = 5
    n_global = 2
    lamb = 0.2
    values = torch.tensor(
        [
            [[-0.6, 0.2], [0.1, -0.4], [0.8, 0.5], [-0.2, 0.9]],
            [[-0.3, 0.4], [0.2, -0.1], [0.6, 0.7], [-0.5, 0.3]],
            [[-0.1, 0.7], [0.4, -0.3], [0.3, 1.0], [-0.7, 0.1]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    official_sigreg = SlicingUnivariateTest(
        EppsPulley(t_max=t_max, n_points=n_points),
        num_slices=num_slices,
    )
    actual = PaperLeJEPA._compute_loss(
        values,
        n_global,
        official_sigreg,
        lamb,
    )
    actual_gradient = torch.autograd.grad(actual[0], values)[0]

    reference_values = values.detach().clone().requires_grad_(True)
    expected = reference_loss(
        reference_values,
        n_global=n_global,
        lamb=lamb,
        num_slices=num_slices,
        t_max=t_max,
        n_points=n_points,
    )
    expected_gradient = torch.autograd.grad(expected[0], reference_values)[0]

    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(actual_value, expected_value, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        actual_gradient,
        expected_gradient,
        rtol=1e-6,
        atol=1e-7,
    )


class ShapeRecordingSigreg(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_shape: tuple[int, ...] | None = None

    def forward(self, projected: torch.Tensor) -> torch.Tensor:
        self.seen_shape = tuple(projected.shape)
        return projected.square().mean()


def test_paper_loss_passes_views_to_sigreg_without_pooling() -> None:
    projected = torch.randn(8, 4, 3)
    sigreg = ShapeRecordingSigreg()

    PaperLeJEPA._compute_loss(projected, 2, sigreg, 0.05)

    assert sigreg.seen_shape == (8, 4, 3)


@pytest.mark.parametrize("lamb", [-0.01, 1.01, math.inf, math.nan])
def test_paper_loss_rejects_invalid_lambda(lamb: float) -> None:
    projected = torch.randn(2, 4, 3)

    with pytest.raises(ValueError, match="paper lambda"):
        PaperLeJEPA._compute_loss(projected, 2, ShapeRecordingSigreg(), lamb)
