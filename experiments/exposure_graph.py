"""Input-only graph and differentiable calibration of a global intensity coordinate."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.hvi_quadratic import polynomial


class ExposureGraph(nn.Module):
    """One edge per unordered pixel pair. No ground truth or fitted coordinate as input."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 2, 1))

    def forward(self, fixed_hvi):
        right, down = self.net(fixed_hvi).sigmoid().chunk(2, dim=1)
        return right[..., :-1], down[..., :-1, :]


def laplacian(z, edges):
    """Apply D-W to each channel without forming an HW x HW matrix."""
    wx, wy = edges
    dx = wx * (z[..., :-1] - z[..., 1:])
    dy = wy * (z[..., :-1, :] - z[..., 1:, :])
    return (F.pad(dx, (0, 1)) - F.pad(dx, (1, 0))
            + F.pad(dy, (0, 0, 0, 1)) - F.pad(dy, (0, 0, 1, 0)))


def share(q, edges, steps, strength):
    """Fixed linear Richardson approximation to (Id + strength L)^-1.

    For four neighbors with weights in [0,1], lambda_max(L) <= 8. Use
    exactly this operator both on the 10 calibration columns and at inference.
    """
    z = q
    for _ in range(steps):
        z = z + (q - z - strength * laplacian(z, edges)) / (1 + 8 * strength)
    return z


def valid_centers(x, y, hops=0):
    """A valid center cannot read any clipped/black target within the stencil."""
    def invalid(rgb):
        peak = rgb.amax(1, keepdim=True)
        return (peak < 4/255) | (peak > 250/255)

    bad = invalid(x) | invalid(y)
    for _ in range(hops):
        horiz = F.max_pool2d(bad.float(), (1, 3), 1, (0, 1))
        vert = F.max_pool2d(bad.float(), (3, 1), 1, (1, 0))
        bad = (horiz + vert) > 0
    return ~bad


def calibration_columns(low, target):
    """Return d and the nine columns of A in the original polynomial order."""
    def fields(x):
        peak = x.amax(1, keepdim=True).clamp_min(1/255)
        features = polynomial(*(x / peak - 1).chunk(3, dim=1))
        return torch.cat((peak.log(), *features), 1)
    return fields(target) - fields(low)


def residual_gram(columns, valid, edges, steps, strength):
    """One normalized Gram per scene. Caller ensures every mask has support."""
    residual = (columns - share(columns, edges, steps, strength)) * valid
    rows = residual.flatten(2)
    counts = valid.sum((2, 3), keepdim=False).unsqueeze(-1)
    return (torch.bmm(rows, rows.transpose(1, 2)) / counts).mean(0)


def fit_coordinate(gram, anchor, ridge):
    """Solve a 9x9 system in double precision without detaching the graph."""
    gram = gram.double()
    lhs = gram[1:, 1:] + ridge * torch.eye(9, device=gram.device, dtype=gram.dtype)
    rhs = ridge * anchor.double() - gram[1:, 0]
    return torch.linalg.solve(lhs, rhs).to(anchor.dtype)


def trace_estimate(probe, edges, steps, strength):
    """Hutchinson estimate of tr(S)/N, per image, for a fixed graph."""
    return (probe * share(probe, edges, steps, strength)).mean((1, 2, 3))
