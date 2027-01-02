"""Directional readouts of the smooth HV correction in i2_hue_residual."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import resize
from experiments.hue_pyramid import ContextBlock, zero_output
from experiments.hue_region import region


def cells(x):
    return F.avg_pool2d(x, 8, ceil_mode=True, count_include_pad=False)


def saturation(rgb):
    peak = rgb.amax(1, keepdim=True)
    return (peak - rgb.amin(1, keepdim=True)) / peak.clamp_min(1.e-7)


def sat_map(rgb):
    return cells(saturation(rgb.float()))


def chromatic_axis(rgb):
    return F.normalize(rgb - rgb.mean(1, keepdim=True), dim=1, eps=1.e-6)


def neighborhood(x):
    return F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)


class Evidence(NamedTuple):
    coarse: torch.Tensor
    proposal: torch.Tensor
    source_gap: torch.Tensor
    trust: torch.Tensor

    def protection(self):
        """Decide separately per image/crop. All comparisons are input-only."""
        drop = self.coarse - self.proposal
        faded = drop > .03
        mass = self.trust * faded
        dims = (-2, -1)
        widespread = faded.float().mean(dims, keepdim=True) > .5
        confirms = (mass * (self.source_gap > 0)).sum(dims, keepdim=True)
        enabled = widespread & (confirms > .5 * mass.sum(dims, keepdim=True))
        strength = .75 * self.trust * torch.sigmoid((self.source_gap + drop) / .03)
        return enabled, strength * enabled


@torch.no_grad()
def evidence(low, coarse_rgb, proposal_rgb):
    # Pool RGB before taking input ratios. Measure the output change *after*
    # per-pixel saturation, since opposite hues can cancel in a pooled RGB.
    src, dst = cells(low.float()), cells(coarse_rgb.float())
    peak = src.amax(1, keepdim=True)
    axis = chromatic_axis(src)
    agreement = (axis * chromatic_axis(dst)).sum(1, keepdim=True).clamp(0, 1)
    weight = peak * saturation(src)
    coherence = torch.linalg.vector_norm(neighborhood(weight * axis), dim=1, keepdim=True)
    coherence = coherence / neighborhood(weight).clamp_min(1.e-6)
    trust = (peak / (peak + .025)) * agreement * coherence.clamp(max=1.)
    return Evidence(sat_map(coarse_rgb), sat_map(proposal_rgb),
                    saturation(src) - saturation(dst), trust)


class Directions(NamedTuple):
    outward: torch.Tensor
    inward: torch.Tensor
    tangent: torch.Tensor
    radius: torch.Tensor

    def weaker(self):
        """Change to the proposal that halves the radial term."""
        return -.5 * (self.outward + self.inward)

    def reverse(self):
        """Opposite half step. An inward reversal may only reach the origin."""
        length = torch.linalg.vector_norm(self.outward, dim=1, keepdim=True)
        factor = (self.radius / length.clamp_min(1.e-6)).clamp(max=.5)
        return -(1. + factor) * self.outward - 1.5 * self.inward


def split_directions(coarse, band):
    """Orthogonal in the quarter-scale HV plane, before upsampling/clamping."""
    # A neutral region has no meaningful hue. Leave its update in the remainder.
    hv = region(coarse[:, :2].detach()).float().clamp(-1., 1.)
    square = hv.square().sum(1, keepdim=True)
    # Match the observed raw guard's soft fade near neutral. Give zero to
    # exactly one half of the split so its derivative is not counted twice.
    dot = (hv * band.float()).sum(1, keepdim=True)
    norm2 = square.clamp_min(1.e-10)
    outward = (torch.where(dot > 0, dot, 0.) / norm2 * hv).to(band.dtype)
    inward = (dot.clamp_max(0.) / norm2 * hv).to(band.dtype)
    return Directions(outward, inward, band - (outward + inward), square.sqrt().to(band.dtype))


@torch.no_grad()
def descriptors(hvi, coarse, band, parts, cues):
    # 3 + 3 + 2 + 3 + 4 channels. Keep the proposal itself differentiable
    # through the synthesis path, not through a second feedback path.
    lengths = [torch.linalg.vector_norm(z, dim=1, keepdim=True) for z in parts[:3]]
    color = resize(torch.cat(cues, 1), band.shape[-2:]).to(band.dtype)
    return torch.cat((region(hvi), region(coarse), band, *lengths, color), 1)


def encoder():
    return nn.Sequential(nn.Conv2d(15, 32, 1), nn.SiLU(), ContextBlock(32))


class DirectionHeads(nn.Module):
    """Three independently parameterized gains, centered at the original proposal."""
    def __init__(self):
        super().__init__()
        self.encode = encoder()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(), zero_output(16, 1))
            for _ in range(3))

    def forward(self, features, parts):
        x = self.encode(features)
        adjustment = torch.cat([head(x) for head in self.heads], 1).tanh()
        change = sum(a * v for a, v in zip(adjustment.chunk(3, 1), parts[:3]))
        return change, 1. + adjustment


class ActionHead(nn.Module):
    """Predict keep, weaken and reverse on the same cells as the teacher."""
    def __init__(self):
        super().__init__()
        self.encode = encoder()
        self.output = zero_output(32, 3)
        with torch.no_grad():
            self.output.bias.copy_(torch.tensor([.90, .08, .02]).log())

    def forward(self, features, weaker, reverse):
        logits = self.output(self.encode(F.avg_pool2d(features, 2, ceil_mode=True)))
        probabilities = logits.float().softmax(1)
        # Keep has zero change. Interpolate the probabilities, not the class IDs.
        w, r = resize(probabilities[:, 1:], weaker.shape[-2:]).to(weaker.dtype).chunk(2, 1)
        return w * weaker + r * reverse, logits


class ActionTargets(NamedTuple):
    logits: torch.Tensor
    candidates: torch.Tensor

    @torch.no_grad()
    def labels(self, target):
        # Prefer the least invasive action within one saturation code of the best.
        # Ignore cells where all three decoded actions have indistinguishable costs.
        costs = (self.candidates - sat_map(target)).abs()
        best = costs.amin(1, keepdim=True)
        valid = (costs.amax(1, keepdim=True) - best) > 1. / 255.
        label = (costs <= best + 1. / 255.).long().argmax(1)
        return label, valid.squeeze(1)

    def loss(self, target):
        label, valid = self.labels(target)
        ce = F.cross_entropy(self.logits.float(), label, reduction='none')
        return (ce * valid).sum() / valid.sum().clamp_min(1), valid.float().mean()
