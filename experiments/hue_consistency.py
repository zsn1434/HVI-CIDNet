"""Scene protection and RGB checks for low-frequency inward HV updates."""
import math

import torch
from torch import nn

from experiments.af_backbone import resize
from experiments.ay import luma
from experiments.hue_direction import cells

CODE = 1. / 255.


def i2(x):
    return luma(x.square()).clamp_min(0).sqrt()


def color_strength(x):
    """Relative weighted channel spread; x is a nonnegative RGB observation."""
    return i2(x - luma(x)) / i2(x).clamp_min(1.e-7)


def mean_field(x):
    return x.mean((-2, -1), keepdim=True)


def cell_dot(x, y):
    # Sum channel products before pooling. Opposing updates should not cancel
    # when estimating the available RGB displacement energy.
    return cells((x * y).mean(1, keepdim=True))


def scene_fraction(low, full, keep, trust, tau):
    """B: fit a single fraction per image from 8x8 cell means."""
    raw, final, restored = [color_strength(cells(x)) for x in (low, full, keep)]
    d = (restored - final).clamp_min(0)
    e = torch.minimum(d, (raw - final).clamp_min(0))
    return mean_field(trust * d * e) / (mean_field(d.square()) + tau.square())


def color_ray(low):
    """One ray carries hue and saturation. Never divide by an unlit pixel."""
    x = cells(low)
    return x / i2(x).clamp_min(CODE)


def rgb_terms(low, light, full, keep):
    """Terms of the quadratic RGB cost, measured on decoded alternatives."""
    reference = resize(color_ray(low), full.shape[-2:]) * light.clamp(0., 1.)
    v = keep - full
    return (cell_dot(reference - full, v), cell_dot(reference, v).abs(),
            cell_dot(v, v))


def robust_step(b, dot, sensitivity, energy, radius):
    """Minimax change relative to b for an uncertain common exposure factor."""
    residual = dot - b * energy
    step = residual.sign() * (residual.abs() - radius * sensitivity).clamp_min(0.)
    target = (b + step / (energy + CODE ** 2)).clamp(0., 1.)
    return target - b


def redistribute(b, step, energy, trust, amount):
    """Conserve the displacement-energy-weighted fraction on the cell grid."""
    # Only exchange protection between cells voting in opposite directions.
    # Multiplying each side by the other side's share gives equal transfer
    # mass without reversing any local decision. Zero evidence stays at b.
    trust = trust * (energy > 0)
    plus = trust * step.clamp_min(0.)
    minus = trust * (-step).clamp_min(0.)
    pos, neg = mean_field(energy * plus), mean_field(energy * minus)
    total = (pos + neg).clamp_min(1.e-20)
    change = plus * (neg / total) - minus * (pos / total)
    # The bounded step is in [-b, 1-b], so no post-hoc clipping is needed.
    return b + amount * change


class Protection(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        self.log_tau = nn.Parameter(torch.tensor(math.log(.01)))
        if spatial:
            self.radius_logit = nn.Parameter(torch.tensor(math.log(1. / 9.)))
            self.amount_logit = nn.Parameter(torch.zeros(()))

    def forward(self, low, light, full, keep, trust, readout='model'):
        # Detached measurements are passed by the caller. Gradients reach the
        # scalar parameters here and the original network through final synthesis.
        tau = self.log_tau.clamp(-12., 0.).exp()
        b = scene_fraction(low, full, keep, trust, tau)
        if not self.spatial or readout == 'scene':
            return b, b.expand_as(trust)
        dot, sensitivity, energy = rgb_terms(low, light, full, keep)
        radius = self.radius_logit.sigmoid() if readout != 'no_margin' else 0.
        step = robust_step(b, dot, sensitivity, energy, radius)
        fraction = redistribute(b, step, energy, trust, self.amount_logit.sigmoid())
        return b, fraction
