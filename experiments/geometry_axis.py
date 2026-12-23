"""Local direction changes on the overlapping windows used by BG Local Structure."""
import torch

from experiments.bg_local import stable_dtype
from experiments.structure_axis import dot, overlap_mean


def geometry_gate(global_direction, local_direction, size):
    """Fold squared sine angles onto the LCA grid, with flat/reversed windows disabled.

    Both inputs have shape [B, 1, 4, N] and contain centered spatial directions.
    This is sensitivity to a change of coordinates, not a confidence probability.
    """
    x, y = stable_dtype(global_direction), stable_dtype(local_direction)
    if x.ndim != 4 or x.shape[1:3] != (1, 4) or x.shape != y.shape:
        raise ValueError('Expected matching [B, 1, 4, N] window directions')
    xx, yy, xy = dot(x, x), dot(y, y), dot(x, y)
    eps = 4.e-8  # Same squared-norm threshold as structure_axis.unit.
    valid = (xx > eps) & (yy > eps) & (xy >= 0)
    # P_perp(y - x) = P_perp(y). Near identical directions, projecting the
    # difference avoids the cancellation of 1 - cos^2. Keep y if x dwarfs it.
    delta = torch.where(xx <= 4 * yy, y - x, y)
    residual = delta - x * (dot(delta, x) / xx.clamp_min(eps))
    angle = dot(residual, residual) / yy.clamp_min(eps)
    weight = torch.where(valid, angle.clamp(0., 1.), 0.)
    return overlap_mean(weight.expand_as(x), size)
