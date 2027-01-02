"""Independent low/high chroma synthesis and bounded selective HV updates."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.hue_pyramid import zero_output
from experiments.hue_region import expand, region


class DualChroma(nn.Module):
    """Two trainable readouts of the shared fine features, before any HV residual."""

    def __init__(self, original_projection):
        super().__init__()
        width = original_projection.in_channels
        # Quarter scale with a large receptive field. The original projection
        # supplies the initial regional color; this path adds two offsets + gain.
        self.area = nn.Sequential(
            nn.Conv2d(width + 36, 64, 1), nn.SiLU(),
            *(layer for d in (1, 2, 3, 1) for layer in (
                nn.Conv2d(64, 64, 3, padding=d, dilation=d), nn.SiLU())),
            zero_output(64, 3))
        # Full scale, with separate near and wide contexts. A constant bias
        # would vanish in the high-pass operation, so skip it in both readouts.
        self.texture = nn.Conv2d(width, 2, 1, bias=False)
        self.copy_projection(original_projection)
        self.reduce = nn.Conv2d(36, 8, 1)
        n = width + 8
        self.contexts = nn.ModuleList(
            nn.Conv2d(n, n, 3, dilation=d, padding=d, groups=n, padding_mode='replicate')
            for d in (1, 2))
        self.mix = zero_output(2 * n, 2, bias=False)

    @torch.no_grad()
    def copy_projection(self, original_projection):
        self.texture.weight.copy_(original_projection.weight)

    def forward(self, features, decoder_hv, projection):
        size = features.shape[-2:]
        pooled = region(features)
        area_input = torch.cat((pooled, region(decoder_hv)), dim=1)
        shift, adjustment = self.area(area_input).tanh().split((2, 1), dim=1)
        gain = 1. + .5 * adjustment
        broad = expand(gain * projection(pooled) + .12 * shift, size)

        source = torch.cat((features, self.reduce(decoder_hv)), dim=1)
        context = torch.cat([F.silu(layer(source)) for layer in self.contexts], dim=1)
        raw = self.texture(features) + .05 * self.mix(context).tanh()
        texture = raw - expand(region(raw), size)
        return broad, texture, gain


def directional_gains(logits):
    """Order is outward, inward, tangent. All three start at exactly one."""
    out, inward, tangent = logits.chunk(3, dim=1)
    # At z=0 the shifted sigmoid is 5/6. Permit stronger attenuation
    # than amplification for inward changes, without forcing any attenuation.
    bias = inward.new_tensor(math.log(5.))
    inward_gain = 1. + .9 * ((inward + bias).sigmoid() - bias.sigmoid())
    return 1. + .5 * out.tanh(), inward_gain, 1. + .5 * tangent.tanh()


def weighted_mean(field, component):
    """Per-image, per-direction mean. No gradients through the energy weights."""
    energy = component.detach().float().square().sum(1, keepdim=True)
    dims = (-2, -1)
    total = energy.sum(dims, keepdim=True)
    mean = (energy * field).sum(dims, keepdim=True) / total.clamp_min(1.e-20)
    return torch.where(total > 0, mean, field.mean(dims, keepdim=True))


def scene_field(b, logits, inward):
    """Redistribute B without changing its inward-energy-weighted mean."""
    vote = logits.float().tanh()
    centered = vote - weighted_mean(vote, inward)
    # |centered| <= 2, so the coefficient remains in [0,1] without clipping.
    return b + .5 * b * (1. - b) * centered


def exposure_loss(primary, peer):
    """Compare the two pre-clip coarse I2 maps on aligned 8x8 areas."""
    a = F.avg_pool2d(primary, 8)
    b = F.avg_pool2d(peer.detach(), 8)
    return F.smooth_l1_loss(a, b, beta=.02)
