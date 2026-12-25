"""Estimate a global gain from a whole frame or four overlapping half-frame votes.

Targets only enter calibration_loss, never the forward path. A vote from the
left half predicts the calibration of the right half (and conversely).
"""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.ay import luma

LOG_LIMIT = math.log(1.5)
FLOOR = 1.0 / 255.0


class Calibration(NamedTuple):
    gain: torch.Tensor  # N x 3 x 1 x 1
    estimates: torch.Tensor  # N x regions x (1 or 3), log gain
    weights: torch.Tensor  # N x regions


def regional_mean(x, cross):
    """Return full image or left, right, top, bottom averages in that order."""
    if not cross:
        return x.mean((2, 3)).unsqueeze(1)
    if x.size(2) % 2 or x.size(3) % 2:
        raise ValueError('Half-region estimates require even feature sizes')
    return torch.stack([part.mean((2, 3)) for dim in (3, 2) for part in x.chunk(2, dim)], 1)


def pool_votes(logs):
    # A shared scalar or plain RGB head produces one vote. Cross-region heads
    # downweight votes farther from the middle two estimates in log space.
    if logs.size(1) == 1:
        weights = torch.ones_like(logs[..., 0])
    else:
        with torch.no_grad():
            center = logs.sort(1).values[:, 1:3].mean(1, keepdim=True)
            deviation = (logs - center).abs().mean(2)
            weights = 1.0 / (0.05 + deviation)
            weights = weights / weights.sum(1, keepdim=True)
    value = (logs * weights.unsqueeze(-1)).sum(1).exp()
    return Calibration(value.expand(-1, 3)[:, :, None, None], logs, weights)


class SceneGain(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ('scalar', 'cnn', 'scene'):
            raise ValueError('Invalid gain estimator')
        self.mode = mode
        # 4x4 pooling and pointwise operations keep the head's receptive field
        # within each source half. The pretrained/shared trunk still sees context.
        self.projection = nn.Sequential(nn.Conv2d(11, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 1), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1 if mode == 'scalar' else 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, low, preview):
        # No gradient incentive to make the preview easier to calibrate.
        x = F.avg_pool2d(low.detach(), 4)
        p = F.avg_pool2d(preview.detach(), 4)
        change = (p + FLOOR).log() - (x + FLOOR).log()
        dark = F.avg_pool2d((low.amin(1, keepdim=True) <= FLOOR).to(x.dtype), 4)
        clipped = F.avg_pool2d((preview.amax(1, keepdim=True) >= 1 - FLOOR).to(x.dtype), 4)
        signals = torch.cat((x, p, change, dark, clipped), 1)
        context = regional_mean(self.projection(signals), self.mode == 'scene')
        return pool_votes(LOG_LIMIT * self.head(context).tanh())


@torch.no_grad()
def target_logs(preview, target, mode):
    def energy(x):
        v = x.float().square()
        return regional_mean(luma(v) if mode == 'scalar' else v, mode == 'scene')

    a, b = energy(preview), energy(target)
    valid = (a >= FLOOR**2) & (b >= FLOOR**2)
    log_ratio = 0.5 * (b.clamp_min(FLOOR**2).log() - a.clamp_min(FLOOR**2).log())
    if mode == 'scene':
        # Cross-predict complementary regions. No labels or opposite-half
        # statistics are needed to form each source vote at inference.
        ix = [1, 0, 3, 2]
        log_ratio, valid = log_ratio[:, ix], valid[:, ix]
    return log_ratio.clamp(-LOG_LIMIT, LOG_LIMIT), valid


def calibration_loss(calibration, preview, target, mode):
    desired, mask = target_logs(preview, target, mode)
    err = F.smooth_l1_loss(calibration.estimates.float(), desired, beta=0.05, reduction='none')
    return (err * mask).sum() / mask.sum().clamp_min(1)


def i2_weights(gain):
    """Equivalent normalized I2 weights before gamut clipping. Diagnostic only."""
    weights = gain.square() * gain.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    return weights / weights.sum(1, keepdim=True)


def adjusted_state(model, coarse, preview, gain, mode, beta=None):
    """Apply one correction, retaining the original hidden-state round-trip residual."""
    if mode not in ('i', 'hv', 'hvi'):
        raise ValueError('Expected i, hv or hvi')
    # Hidden HVI can be outside the decoded RGB gamut. Use a difference so
    # that unit gains leave even these hidden states untouched.
    original = model.encode_color(preview, beta)
    new = model.encode_color((preview * gain).clamp(0.0, 1.0), beta)
    if mode == 'hvi':
        return coarse + (new - original)
    v0, i0 = original.split((2, 1), 1)
    v1, i1 = new.split((2, 1), 1)
    r0, r1 = model.radius(i0), model.radius(i1)
    if mode == 'i':
        # Move the old chromaticity to the new intensity without changing saturation.
        delta = torch.cat((v0 * (r1 / r0 - 1.0), i1 - i0), 1)
    else:
        # Move the new chromaticity to the old intensity.
        delta = torch.cat((v1 * (r0 / r1) - v0, torch.zeros_like(i0)), 1)
    return coarse + delta
