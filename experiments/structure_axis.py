"""Overlapping spatial directions for BG Local's quarter-resolution exchange."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg_brightness
from experiments.bg_local import FLOOR, stable_dtype


class StructureGuide(NamedTuple):
    direction: torch.Tensor  # B x 1 x 4 x windows, centered log intensity
    beta: torch.Tensor       # B x 1 x windows, local coefficient (not the RGB decoder's beta)
    parallel: torch.Tensor   # B x 2 x H/4 x W/4, averaged over spatial windows
    residual: torch.Tensor


def windows(x):
    """Four sites at stride 1. Each site stands for a 4x4 patch of input pixels."""
    patches = F.unfold(x, kernel_size=2).reshape(*x.shape[:2], 4, -1)
    return patches - patches.mean(2, keepdim=True)


def overlap_mean(patches, size):
    """Undo the overlapping extraction without darkening edges or amplifying interiors."""
    out = F.fold(patches.flatten(1, 2), size, kernel_size=2)
    count = F.fold(torch.ones_like(patches[:1, 0]), size, kernel_size=2)
    return out / count


def dot(a, b):
    return (a * b).sum(2, keepdim=True)


def unit(x):
    energy = dot(x, x)
    return torch.where(energy > 4.e-8, x * energy.clamp_min(4.e-8).rsqrt(), 0.)


def split_chroma(z, direction):
    """Project each chroma component over positions, never across the two color axes."""
    axis = unit(direction)
    parallel = axis * dot(axis, z)
    return parallel, z - parallel


def select_beta(peak, moment, beta, raw, temperature):
    """Soft search over a constrained Rayleigh quotient in a local orthonormal frame.

    peak and moment contain centered log M and log I_r. The learned score matrix
    is PSD by construction. It is not assumed to be a calibrated noise covariance.
    """
    # Start Gram-Schmidt with the more stable candidate. Collinear candidates
    # cannot rotate the local axis, so keep the image beta there.
    first_is_peak = dot(peak, peak) >= dot(moment, moment)
    first = unit(torch.where(first_is_peak, peak, moment))
    other = torch.where(first_is_peak, moment, peak)
    second = unit(other - first * dot(first, other))

    # K = A A^T / tr(A A^T), A lower triangular and initially the identity.
    a, b, c = raw.flatten(2).unsqueeze(2).tanh().chunk(3, dim=1)
    a, c = 1. + a, 1. + c
    trace = (a.square() + b.square() + c.square()).clamp_min(1.e-8)
    grid = peak.new_tensor([0., .25, .5, .75, 1.]).view(1, 5, 1, 1)
    directions = unit(peak + grid * (moment - peak))
    x, y = dot(directions, first), dot(directions, second)
    scores = ((a * x + b * y).square() + (c * y).square()) / trace

    # A Binomial(4, beta) prior has expectation beta on this grid. A constant
    # score thus preserves the image coordinate, including the two endpoints.
    p = beta
    q = 1 - p
    prior = torch.cat((q**4, 4*p*q**3, 6*p**2*q**2, 4*p**3*q, p**4), dim=1)
    weights = prior * (scores / temperature).softmax(dim=1)
    local = (weights * grid).sum(1, keepdim=True) / weights.sum(1, keepdim=True).clamp_min(1.e-30)
    return torch.where(dot(second, second) > .5, local, beta).squeeze(2)


class StructureAxis(nn.Module):
    """Input-only local score estimation. The reference is used solely by alignment_loss."""
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 3, 2))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, rgb, hvi, radius, beta, order, *, adaptive=True, temperature=.2, shuffle=False,
                return_global=False):
        rgb, hvi, beta = map(stable_dtype, (rgb, hvi, beta))
        m = rgb.amax(1, keepdim=True)
        r = bg_brightness.channel_moment(rgb, m, order).log() / order
        log_m = m.clamp_min(FLOOR).log()
        # Remove the intensity-dependent radius before measuring actual chroma.
        radius = stable_dtype(radius)
        z = hvi[:, :2] / radius.clamp_min(FLOOR)
        low = F.avg_pool2d(torch.cat((log_m, r, z), dim=1), 4)
        peak, response, color = windows(low).split((1, 1, 2), 1)
        if adaptive:
            raw = stable_dtype(self.score(low))
            local = select_beta(peak, peak + response, beta, raw, temperature)
        else:
            local = beta.reshape(-1, 1, 1).expand(len(rgb), 1, peak.shape[-1])
        direction = peak + local.unsqueeze(2) * response
        # Misalign only the projection. The training target retains the true correspondence.
        axis = direction.roll(direction.shape[-1] // 2, -1) if shuffle else direction
        parts = split_chroma(color, axis)
        folded = overlap_mean(torch.cat(parts, dim=1), low.shape[-2:])
        # Keep the original dark-color attenuation on the injected features.
        aligned, residual = (folded * F.avg_pool2d(radius, 4)).chunk(2, dim=1)
        guide = StructureGuide(direction, local, aligned, residual)
        if return_global:
            # Use the exact same log floor, pooling and centering for the two directions.
            return guide, peak + beta * response
        return guide


def alignment_loss(direction, low, target, kind, *, return_coverage=False):
    """One minus the normalized projection energy onto a fixed reference direction."""
    with torch.no_grad():
        low_m = stable_dtype(low).amax(1, keepdim=True)
        target = stable_dtype(target)
        gt_m = target.amax(1, keepdim=True)
        gt = gt_m if kind == 'max' else ay.luma(target)
        ref = windows(F.avg_pool2d(gt.clamp_min(FLOOR).log(), 4))
        # A very dark or saturated sample anywhere in the 8x8 support can
        # dominate log contrast. Exclude it for this auxiliary target only.
        valid = (low_m >= 4/255) & (low_m <= 250/255) & (gt_m >= 4/255) & (gt_m <= 250/255)
        valid = (F.avg_pool2d(valid.float(), 8, stride=4) == 1).flatten(2).unsqueeze(2)
        valid = valid & (dot(ref, ref) > 4.e-8)
    cosine = dot(unit(direction), unit(ref))
    error = (1. - cosine.square()).clamp_min(0.)
    count = valid.sum()
    loss = (error * valid).sum() / count.clamp_min(1)
    if return_coverage:
        return loss, count / valid.numel()
    return loss
