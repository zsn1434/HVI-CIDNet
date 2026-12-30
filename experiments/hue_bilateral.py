"""Spatially and photometrically varying RGB corrections for an I2 + Hue draft."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.hue_pyramid import ContextBlock, zero_output


def slice_grid(grid, intensity):
    """Interpolate B x C x D x h x w coefficients at each input pixel and I2."""
    _, _, depth, _, _ = grid.shape
    height, width = intensity.shape[-2:]
    # Keep the position grid accurate at full image resolution under autocast.
    dtype = torch.float64 if grid.dtype == torch.float64 else torch.float32

    def centers(n):
        return (torch.arange(n, device=grid.device, dtype=dtype) + .5) * (2. / n) - 1.

    # Spatial coordinates use pixel centers. The first and last *intensity knots*
    # are at I2=0 and I2=1, so map these to the first and last voxel centers.
    z = (intensity[:, 0].to(dtype).clamp(0., 1.) * 2. - 1.) * (1. - 1. / depth)
    x = centers(width).expand_as(z)
    y = centers(height)[:, None].expand_as(z)
    coords = torch.stack((x, y, z), dim=-1).unsqueeze(1)
    # For a 5D input PyTorch's 'bilinear' mode is trilinear.
    coeff = F.grid_sample(grid.to(dtype), coords, mode='bilinear',
                          padding_mode='border', align_corners=False)
    return coeff.squeeze(2).to(grid.dtype)


def affine_delta(coeff, rgb):
    """Three row-major affine rows [dR, dG, dB, bias] relative to identity."""
    rows = coeff.unflatten(1, (3, 4))
    return (rows[:, :, :3] * rgb.unsqueeze(1)).sum(2) + rows[:, :, 3]


class BilateralMapping(nn.Module):
    """Return a correction to the HVI proposal, before the two baseline heads."""

    def __init__(self):
        super().__init__()
        self.depth = 8
        self.context = nn.Sequential(
            nn.Conv2d(72 + 72 + 7, 64, 1), nn.SiLU(),
            nn.Conv2d(64, 80, 3, stride=2, padding=1), nn.SiLU(), ContextBlock(80),
            nn.Conv2d(80, 96, 3, stride=2, padding=1), nn.SiLU(), ContextBlock(96))
        self.scene = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(96, 96, 1),
                                   nn.SiLU(), nn.Conv2d(96, 96, 1))
        self.coefficients = zero_output(96, self.depth * 12)
        # Seed a trainable RGB-residual embedding with two opponent axes and
        # a gray axis. This is not an extra RGB->HVI conversion of the input.
        self.to_hvi = nn.Conv2d(3, 3, 1, bias=False)
        with torch.no_grad():
            w = self.to_hvi.weight
            w[:, :, 0, 0].copy_(w.new_tensor([[1., -.5, -.5],
                                               [0., math.sqrt(3) / 2, -math.sqrt(3) / 2],
                                               [.299, .587, .114]]))
        self.local = nn.Sequential(nn.Conv2d(7, 16, 1), nn.SiLU(),
                                   nn.Conv2d(16, 16, 3, padding=1, groups=16),
                                   nn.SiLU(), zero_output(16, 3))

    def forward(self, low, intensity, draft, hv, light):
        pixels = torch.cat((low, intensity, draft), 1)
        small = F.adaptive_avg_pool2d(pixels, hv.shape[-2:])
        context = self.context(torch.cat((hv, light, small), 1))
        grid = self.coefficients(context + self.scene(context)).unflatten(1, (12, self.depth))
        coeff = slice_grid(grid, intensity)
        mapped = self.to_hvi(affine_delta(coeff, low))
        # Keep corrections bounded in the original HVI frame. Both paths
        # predict exactly zero when initialized, even on fully black inputs.
        return .15 * mapped.tanh() + .05 * self.local(pixels).tanh()
