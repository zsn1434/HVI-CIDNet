"""Laplacian-pyramid refinement of the additive HV correction."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import resize
from experiments.hue_pyramid import stage, zero_output


def _down(x):
    return F.avg_pool2d(x, 2, ceil_mode=True, count_include_pad=False)


def _residual(x):
    return x - resize(_down(x), x.shape[-2:])


def pyramid(x):
    """Quarter-scale base, half-scale contour band and full-scale detail band."""
    half = _down(x)
    low = _down(half)
    return low, half - resize(low, half.shape[-2:]), x - resize(half, x.shape[-2:])


class FrequencyChroma(nn.Module):
    """Predict only an extra HV residual. The original fine head stays active."""

    def __init__(self):
        super().__init__()
        # Process the wide decoder features only at 1/4 resolution.
        self.low = stage(2 * 72 + 8, 80, 4)
        self.mid = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            zero_output(32, 2, bias=False),
        )
        self.high = nn.Sequential(nn.Conv2d(8, 12, 1), nn.SiLU(), zero_output(12, 2))

    def forward(self, hvi, coarse, detail, hv, light):
        # Decompose all inputs together. The original and restored intensity
        # bands supply signed contours at the same scale as the two HV fields.
        low, mid, high = pyramid(torch.cat((hvi, coarse, detail), 1))
        shift, gain = self.low(torch.cat((low, hv, light), 1)).tanh().chunk(2, 1)
        # Shift broad colors and adjust up to half of the existing low-band update.
        base = .12 * shift + .5 * gain * low[:, 6:]
        # Suppress new low-frequency offsets from the two finer scales.
        contours = .05 * _residual(self.mid(mid).tanh())
        texture = high[:, 3:5] + high[:, 6:]
        # Only modulate existing fine-scale color. No new texture on a flat HV field.
        fine = .15 * _residual(self.high(high).tanh() * texture)
        half = resize(base, mid.shape[-2:]) + contours
        return resize(half, high.shape[-2:]) + fine
