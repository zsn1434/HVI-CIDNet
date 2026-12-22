"""Continuous intensity coordinates and training-only neutral response estimates."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from experiments.ay import luma
from experiments.bg_local import stable_dtype


def log_endpoints(rgb):
    """Return log2 MaxRGB and log2 weighted RMS in half-code-offset 8-bit units."""
    x = stable_dtype(rgb) * 255. + .5
    return x.amax(1, keepdim=True).log2(), .5 * luma(x.square()).log2()


def coordinates(rgb, context=False):
    """The three table axes refer to signal values, never to spatial tiles."""
    rgb = stable_dtype(rgb)
    x = rgb * 255. + .5
    m = x.amax(1, keepdim=True).log2()
    if not context:
        fractions = x / x.sum(1, keepdim=True)
        return torch.cat((m / 8, fractions[:, :1], fractions[:, 2:]), dim=1).clamp(0., 1.)

    # Separable Gaussian neighbourhood at every pixel. Only the lookup uses smoothing.
    t = torch.arange(-8, 9, device=x.device, dtype=x.dtype)
    kernel = (-t.square() / 8).softmax(0)
    row = kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    smoothed = F.conv2d(F.pad(rgb, (8, 8, 0, 0), mode='replicate'), row, groups=3)
    smoothed = F.conv2d(F.pad(smoothed, (0, 0, 8, 8), mode='replicate'), row.transpose(2, 3), groups=3)
    fm, fr = log_endpoints(smoothed)
    r = .5 * luma(x.square()).log2()
    return torch.cat((m - fm + .5, m - r, fm - fr), dim=1).clamp(0., 1.)


def lookup(table, points):
    """Trilinear lookup of a shared [axis0,axis1,axis2] table for a BCHW batch."""
    n = points.shape[0]
    # grid_sample indexes W,H,D in that order, so reverse the feature axes.
    grid = points.flip(1).movedim(1, -1).mul(2).sub(1).unsqueeze(1)
    values = table.to(grid.dtype).expand(n, 1, *table.shape)
    return F.grid_sample(values, grid, mode='bilinear', padding_mode='border',
                         align_corners=True).squeeze(2)


class GrayResponse(NamedTuple):
    slope: torch.Tensor
    offset: torch.Tensor
    valid: torch.Tensor


@torch.no_grad()
def gray_response(low, target):
    """Fit one log response per full-image thumbnail pair, independently of beta."""
    low, target = stable_dtype(low), stable_dtype(target)
    lm, lr = log_endpoints(low)
    hm, hr = log_endpoints(target)
    a, b = .5 * (lm + lr), .5 * (hm + hr)

    def saturation(x):
        x = x * 255. + .5
        return 1. - x.amin(1, keepdim=True) / x.amax(1, keepdim=True)

    valid = (lm > 1) & (lm < 7.9) & (hm > 3) & (hm < 7.95)
    prior = valid * torch.exp(-(saturation(low) / .4).square() - (saturation(target) / .2).square())
    weight = prior

    def total(x):
        return x.sum((2, 3), keepdim=True)

    for step in range(4):
        denom = total(weight).clamp_min(1.e-8)
        ax, by = total(weight * a) / denom, total(weight * b) / denom
        var = total(weight * (a - ax).square()) / denom
        cov = total(weight * (a - ax) * (b - by)) / denom
        if step == 0:
            # No usable gray anchors or no brightness spread: skip this example's auxiliary term.
            supported = (denom >= 8.) & (var > 1.e-4)
        slope = ((cov + .02 * .7) / (var + .02)).clamp(.25, 1.75)
        offset = by - slope * ax
        weight = prior / (b - slope * a - offset).abs().clamp_min(.15)
    return GrayResponse(slope, offset, supported)


def response_error(low, target, beta, curve, reference):
    """Color-dependent deviation from a fixed target. Only beta receives gradients."""
    with torch.no_grad():
        m, r = log_endpoints(low)
        tm, tr = log_endpoints(target)
        if reference == 'max':
            gt = tm
        elif reference == 'y':
            gt = luma(stable_dtype(target) * 255. + .5).log2()
        elif reference == 'mid':
            gt = (tm + tr) * .5
        else:
            raise ValueError(f'Unknown gray target: {reference}')
        mask = curve.valid & (m > 0) & (target.amax(1, keepdim=True) < 250 / 255)
    error = curve.slope * (m + stable_dtype(beta) * (r - m)) + curve.offset - gt
    return error, mask


def masked_error(error, mask):
    """Average within an image before averaging images. Empty masks give a differentiable zero."""
    values = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.1, reduction='none')
    counts = mask.sum((1, 2, 3))
    return ((values * mask).sum((1, 2, 3)) / counts.clamp_min(1)).mean()
