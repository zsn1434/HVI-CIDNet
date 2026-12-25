"""Local order measurements for BG. All intensities are in the [0, 1] RGB scale."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.ay import luma

CODE = 1. / 255.
STEP = 4  # four cells of the half-resolution grid, i.e. eight image pixels


def center_ring(value):
    """Average disjoint 2x2 centres and their 6x6 minus 2x2 surroundings.

    Pooling the eight adjacent cells is equivalent to averaging the 32 ring pixels.
    Border cells only count neighbours actually present in the image.
    """
    center = F.avg_pool2d(value, 2)
    total = F.avg_pool2d(center, 3, 1, 1, divisor_override=1)
    count = F.avg_pool2d(torch.ones_like(center[:, :1]), 3, 1, 1, divisor_override=1)
    ring = torch.where(count > 1, (total - center) / (count - 1).clamp_min(1), center)
    return center, ring


def ring_alpha(rgb):
    """Bounded fit to the ring mean, regularized by one 8-bit code squared."""
    y = luma(rgb)
    center, ring = center_ring(y)
    d = F.avg_pool2d(rgb.amax(1, keepdim=True) - y, 2)
    return ((ring - center) * d / (d.square() + CODE ** 2)).clamp(0., 1.)


def saturation(rgb):
    m = rgb.amax(1, keepdim=True)
    return (m - rgb.amin(1, keepdim=True)) / m.clamp_min(1.e-8)


def relative_peak(rgb):
    m = rgb.amax(1, keepdim=True)
    return (m - luma(rgb)) / m.clamp_min(1.e-8)


def differences(x):
    """Right and down pairs, packed along channels. A missing pair has zero contrast."""
    right = F.pad(x[..., :-STEP] - x[..., STEP:], (0, min(STEP, x.size(-1))))
    down = F.pad(x[..., :-STEP, :] - x[..., STEP:, :], (0, 0, 0, min(STEP, x.size(-2))))
    return torch.cat((right, down), 1)


def distribute(flow):
    """Add to one endpoint and subtract from the other, with no edge wraparound."""
    right, down = flow.chunk(2, 1)
    left = F.pad(right, (STEP, 0))[..., :right.size(-1)]
    up = F.pad(down, (0, 0, STEP, 0))[..., :down.size(-2), :]
    return (right - left + down - up) / 4.


class PairVotes(NamedTuple):
    logits: torch.Tensor
    direction: torch.Tensor
    active: torch.Tensor

    def loss(self, target, margin):
        """GT selects the correct source only for unambiguous, conflicting pairs."""
        delta = differences(F.avg_pool2d(target.detach(), 2))
        valid = self.active & (delta.abs() >= margin)
        correct = (delta * self.direction > 0).to(self.logits.dtype)
        ce = F.binary_cross_entropy_with_logits(self.logits, correct, reduction='none')
        return (ce * valid).sum() / valid.sum().clamp_min(1)


class OrderGuide(nn.Module):
    """Shared pair rule, with independent parameters for brightness and saturation."""
    def __init__(self, threshold, extra_channels=0):
        super().__init__()
        self.threshold = threshold
        self.net = nn.Sequential(nn.Conv2d(5 + extra_channels, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, source, predicted, extra=None):
        # Measure relationships without giving the backbone an incentive to flip
        # its draft to change a training label. The learned vote remains differentiable.
        with torch.no_grad():
            center, ring = center_ring(source)
            draft = F.avg_pool2d(predicted, 2)
            low, around, pred = differences(torch.cat((center, ring, draft), 1)).reshape(
                center.size(0), 2, 3, *center.shape[-2:]).unbind(2)
            sign = low.sign()
            active = (low.abs() >= self.threshold) & (sign * around > 0) & (sign * pred < 0)
            # The two orientations share the MLP. Features are invariant to swapping endpoints.
            def midpoint(x):
                return x[:, None] - .5 * differences(x).reshape(x.size(0), 2, -1, *x.shape[-2:])

            features = [torch.stack((low.abs(), around * sign, pred * sign), 2),
                        midpoint(torch.cat((center, draft), 1))]
            if extra is not None:
                features.append(midpoint(F.avg_pool2d(extra, 2)))
            features = torch.cat(features, 2).flatten(0, 1)
            scale = .5 * (low.abs() + pred.abs()).clamp(max=.5)

        logits = self.net(features).reshape_as(low)
        # Zero logits give zero update. Positive logits favour the input order.
        flux = active * sign * scale * torch.tanh(.5 * logits)
        return distribute(flux), PairVotes(logits, sign, active)
