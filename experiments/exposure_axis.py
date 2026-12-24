"""Homogeneous RGB intensity coordinates and color-direction changes for BG Local."""
import torch
from torch.nn import functional as F


def _stable(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _log_floor(*tensors):
    # d log(x) / dx must also fit when cast back to a half-precision color ray.
    return torch.finfo(torch.float16).tiny if any(
        x.dtype == torch.float16 for x in tensors if x is not None) else 1.e-6


def axis_weights(rgb, window=1):
    """Normalize nonnegative input RGB by its sum, using a neutral axis at black."""
    if not isinstance(window, int) or window < 1 or window % 2 == 0:
        raise ValueError('window must be a positive odd integer')
    x = _stable(rgb)
    if window > 1:
        x = F.avg_pool2d(x, window, stride=1, padding=window // 2, count_include_pad=False)
    total = x.sum(1, keepdim=True)
    nonblack = total > 0
    return torch.where(nonblack, x / torch.where(nonblack, total, 1.), 1. / 3.)


def _dot(weights, rgb):
    return (_stable(weights) * _stable(rgb)).sum(1, keepdim=True)


def _endpoint(rgb, weights, mode):
    if mode == 'p':
        # P recomputes its own weights on both the input and the decoded ray.
        return _dot(axis_weights(rgb), rgb)
    if mode in ('anchor', 'blend'):
        return _dot(weights, rgb)
    raise ValueError(f'Unknown exposure axis mode: {mode}')


def intensity(rgb, weights, beta, mode):
    """Evaluate P, the fixed input projection, or its geometric blend with MaxRGB."""
    half = rgb.dtype == torch.float16 or (weights is not None and weights.dtype == torch.float16)
    rgb = _stable(rgb)
    end = _endpoint(rgb, weights, mode)
    if mode != 'blend':
        return end
    peak = rgb.amax(1, keepdim=True)
    beta = torch.as_tensor(beta, dtype=peak.dtype, device=peak.device)
    # A nonblack ray can be orthogonal to the input axis. Keep log(0) out of
    # the graph and resolve 0**0 explicitly at the pure MaxRGB endpoint.
    valid = end > 0
    ratio = end / torch.where(peak > 0, peak, 1.)
    if half:
        # A subnormal overlap can make d(ratio**beta)/d(ratio) overflow FP16.
        # Below the first normal value use the segment joining it to zero.
        bounded = ratio.clamp_min(torch.finfo(torch.float16).tiny)
        mixed = peak * (beta * bounded.log()).exp() * (ratio / bounded)
    else:
        mixed = peak * (beta * torch.where(valid, ratio, 1.).log()).exp()
    return torch.where(beta == 0, peak, torch.where((beta == 1) | ~valid, end, mixed))


def coordinate_response(rgb, weights, mode):
    """Log endpoint-to-peak ratio, zero at black and bounded for disjoint rays."""
    floor = _log_floor(rgb, weights)
    rgb = _stable(rgb)
    peak = rgb.amax(1, keepdim=True)
    ratio = _endpoint(rgb, weights, mode) / torch.where(peak > 0, peak, 1.)
    return torch.where(peak > 0, ratio, 1.).clamp_min(floor).log()


def exposure_drift(input_ray, current_ray, weights):
    """Signed log gain beyond MaxRGB, using two peak-normalized RGB directions."""
    floor = _log_floor(input_ray, current_ray, weights)
    before = _dot(weights, input_ray)
    after = _dot(weights, current_ray)
    return after.clamp_min(floor).log() - before.clamp_min(floor).log()
