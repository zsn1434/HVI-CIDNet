"""Observation-derived references for the complete BG Anchor models. No target inputs."""
import torch
from torch.nn import functional as F

from experiments.ay import luma

GROUPS = ('relative', 'transport', 'consensus')
BINS = 1024


def _code(y):
    return (y.float().clamp(0, 1) * (BINS - 1)).round().long().flatten(2)


@torch.no_grad()
def scene_cdf(rgb):
    """Compact full-frame mid-CDF for the I stem, including during crop training."""
    index = _code(luma(rgb.float()))
    counts = index.new_zeros(index.shape[0], 1, BINS)
    counts.scatter_add_(2, index, torch.ones_like(index))
    return (counts.cumsum(2).float() - 0.5 * counts.float()) / index.shape[2]


@torch.no_grad()
def scene_rank(rgb, cdf=None):
    if cdf is None:
        cdf = scene_cdf(rgb)
    if cdf.shape != (rgb.shape[0], 1, BINS):
        raise ValueError('Expected one full-frame brightness CDF per input')
    y = luma(rgb.float())
    return cdf.gather(2, _code(y)).reshape_as(y) - 0.5


def regions(x):
    """Approx. 10 px per sample. Reconstruct dense maps with bilinear interpolation."""
    h, w = x.shape[-2:]
    return F.adaptive_avg_pool2d(x.float(), (max(1, h // 10), max(1, w // 10)))


def rank(x):
    """Spatial midrank per image/channel, tying negligible pooling roundoff."""
    v = x.float().flatten(2).contiguous()
    ordered = v.sort(dim=-1).values
    # Adaptive cells can contain different pixel counts. Without a tolerance,
    # identical patches can acquire completely different ranks after pooling.
    left = torch.searchsorted(ordered, v - 4.e-6)
    right = torch.searchsorted(ordered, v + 4.e-6, right=True)
    return ((left + right).float() / (2 * v.size(-1))).reshape_as(x)


def transport(values, positions, levels=16):
    """Read the distribution of values at the supplied relative positions."""
    ordered = values.flatten(2).sort(dim=-1).values
    count = min(levels, ordered.size(-1))
    table = F.adaptive_avg_pool1d(ordered, count)
    idx = (positions.flatten(2) * count - .5).clamp(0, count - 1)
    lo = idx.long()
    hi = (lo + 1).clamp_max(count - 1)
    return torch.lerp(table.gather(2, lo), table.gather(2, hi), idx - lo).reshape_as(positions)


def agree(a, b):
    """Retain only the shared direction, bounded by the weaker observation."""
    na = torch.linalg.vector_norm(a, dim=1, keepdim=True)
    nb = torch.linalg.vector_norm(b, dim=1, keepdim=True)
    ua, ub = a / na.clamp_min(1.e-6), b / nb.clamp_min(1.e-6)
    confidence = (ua * ub).sum(1, keepdim=True).clamp(0, 1)
    return confidence * torch.minimum(na, nb) * (ua + ub) * .5


@torch.no_grad()
def exposure_reference(group, low, low_hvi, draft, draft_rgb):
    """Cues share the current field of view. Never compare crop ranks with scene ranks."""
    low_i = low_hvi[:, 2:]
    gap = rank(luma(low)) - rank(luma(draft_rgb))
    if group == 'relative':
        ref_i = low_i
    else:
        order = rank(draft[:, 2:])
        ref_i = transport(low_i, order)
        if group == 'consensus':
            gap = agree(gap, rank(low_i) - order)
    return torch.cat((low_hvi[:, :2], ref_i), 1), gap


def composition(rgb):
    return rgb / rgb.sum(1, keepdim=True).clamp_min(1.e-8)


@torch.no_grad()
def color_reference(group, low, preview):
    """Signed RGB composition difference. Neither brightness gains nor raw HV radii."""
    p = composition(preview)
    measured = low
    if group == 'transport':
        measured = transport(preview, rank(low))
    elif group == 'consensus':
        gain = preview.mean((2, 3), keepdim=True) / low.mean((2, 3), keepdim=True).clamp_min(1.e-6)
        measured = low * gain
    delta = composition(measured) - p
    if group == 'consensus':
        delta = agree(composition(low) - p, delta)
    # A black measurement cannot support a chromatic correction.
    valid = (low.sum(1, keepdim=True) > 1.e-6) & (preview.sum(1, keepdim=True) > 1.e-6)
    return torch.where(valid & (measured.sum(1, keepdim=True) > 1.e-6), delta, 0.)
