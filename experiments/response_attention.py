"""Contrast and coordinate response as spatial weights for CIDNet's channel attention."""
from typing import NamedTuple

import torch
from torch.nn import functional as F


class ResponseStats(NamedTuple):
    contrast: torch.Tensor
    sensitivity: torch.Tensor
    covariance: torch.Tensor


def _stable(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def response_statistics(log_i, response):
    """Population statistics on overlapping 3x3 neighborhoods at the LCA resolution.

    The caller pools log I_beta and d(log I_beta)/d beta to the feature grid first.
    Center before squaring to avoid cancellation for nearly flat log intensities.
    """
    if log_i.ndim != 4 or log_i.shape[1] != 1 or response.shape != log_i.shape:
        raise ValueError('log_i and response must have the same Bx1xHxW shape')
    b, _, h, w = log_i.shape
    fields = _stable(torch.cat((log_i, response), dim=1))
    padded = torch.cat((fields, torch.ones_like(fields[:, :1])), dim=1)
    windows = F.unfold(padded, 3, padding=1).reshape(b, 3, 9, h, w)
    valid = windows[:, 2:]
    count = valid.sum(2, keepdim=True)
    # Subtracting the center first makes constant patches exactly zero at all borders.
    delta = (windows[:, :2] - fields.unsqueeze(2)) * valid
    centered = (delta - delta.sum(2, keepdim=True) / count) * valid * count.rsqrt()
    light, color = centered.unbind(dim=1)
    contrast, sensitivity = torch.linalg.vector_norm(centered, dim=2).chunk(2, dim=1)
    return ResponseStats(contrast, sensitivity, (light * color).sum(dim=1, keepdim=True))


def response_weight(stats, mode='joint'):
    """Split sites by the strength and sign of local contrast's response to beta."""
    c, d, cov = stats
    if mode == 'contrast':
        return (c / (c + .05)).square()
    scale = (c + .05) * (d + .05)
    if mode == 'product':
        return c * d / scale
    # Var(log I_beta)' = 2 cov. Use (1 + correlation)/2 without dividing by c*d.
    weight = ((c * d + cov) / (2 * scale)).clamp(0., 1.)
    if mode == 'joint':
        return weight
    if mode == 'shuffle':
        h, w = weight.shape[-2:]
        return torch.roll(weight, shifts=(h // 2, w // 2), dims=(-2, -1))
    raise ValueError(f'Unknown response mode: {mode}')


def response_cab(cab, x, y, weight, *, responsive_x=None, responsive_y=None):
    """Mix two channel affinities. Optional second inputs reuse the SAME CAB projections.

    All inputs are pre-normalized. With neither override both groups share Q, K and V
    exactly as in the original response experiment.
    """
    b, c, h, w = x.shape
    if y.shape != x.shape or weight.shape != (b, 1, h, w):
        raise ValueError('Expected matching feature maps and Bx1xHxW spatial weights')
    q = cab.q_dwconv(cab.q(x))
    k, v = cab.kv_dwconv(cab.kv(y)).chunk(2, dim=1)
    q2 = q if responsive_x is None else cab.q_dwconv(cab.q(responsive_x))
    k2, v2 = (k, v) if responsive_y is None else cab.kv_dwconv(cab.kv(responsive_y)).chunk(2, dim=1)
    shape = (b, cab.num_heads, c // cab.num_heads, h * w)
    with torch.autocast(device_type=x.device.type, enabled=False):
        def heads(t):
            return _stable(t.reshape(shape))

        query, key, value = heads(q), heads(k), heads(v)
        query2 = query if responsive_x is None else heads(q2)
        key2, value2 = (key, value) if responsive_y is None else (heads(k2), heads(v2))
        gate = weight.to(query.dtype).reshape(b, 1, 1, h * w)
        # Gradients return to the convolution dtype. In fp16 a 1e6 inverse norm
        # can overflow when just one branch is black and the other has signal.
        min_energy = 1.e-6 if q.dtype == torch.float16 else 1.e-12

        def affinity(mask, query, key):
            # Equivalent to normalizing q*sqrt(mask) and k*sqrt(mask). Moving the
            # weight into the dot products avoids singular sqrt gradients at 0.
            mask = torch.where(mask.sum(-1, keepdim=True) > 0, mask, 1.)
            weighted_q = query * mask
            q_norm = (weighted_q * query).sum(-1, keepdim=True).clamp_min(min_energy).rsqrt()
            k_norm = (key.square() * mask).sum(-1, keepdim=True).clamp_min(min_energy).rsqrt()
            cosine = (weighted_q @ key.transpose(-2, -1)) * q_norm * k_norm.transpose(-2, -1)
            return (cosine * cab.temperature).softmax(dim=-1)

        base = affinity(1 - gate, query, key)
        responsive = affinity(gate, query2, key2)
        mixed = torch.lerp(base @ value, responsive @ value2, gate)
    return cab.project_out(mixed.reshape(b, c, h, w).to(v.dtype))
