"""Edit the regional component of the HV fine update, keeping its detail path intact."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import resize
from experiments.hue_bilateral import slice_grid
from experiments.hue_pyramid import ContextBlock, zero_output


def down(x):
    return F.avg_pool2d(x, 2, ceil_mode=True, count_include_pad=False)


def region(x):
    return down(down(x))


def expand(low, size):
    half = tuple((n + 1) // 2 for n in size)
    return resize(resize(low, half), size)


def gain(logit):
    # Same gain for H and V, with room to both attenuate and amplify.
    return 1.5 * torch.sigmoid(logit)


class SharedGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(()))

    def forward(self, hvi, coarse, detail, band, radius):
        return gain(self.logit), None


class BilateralColor(nn.Module):
    """Slice a position/intensity grid AFTER the coarse head, in HV coordinates only."""

    def __init__(self):
        super().__init__()
        self.knots = 8
        self.encode = nn.Sequential(
            nn.Conv2d(8, 48, 3, stride=2, padding=1), nn.SiLU(), ContextBlock(48),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(), ContextBlock(64))
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(64, 64, 1), nn.SiLU())
        # A shared gain and a 2 x 3 affine residual on [H_coarse, V_coarse, 1].
        self.output = zero_output(64, 7 * self.knots)

    def forward(self, hvi, coarse, detail, band, radius):
        c = region(coarse)
        x = self.encode(torch.cat((region(hvi), c, band), 1))
        grid = self.output(x + self.context(x)).unflatten(1, (7, self.knots))
        coeff = slice_grid(grid, c[:, 2:])
        affine = coeff[:, 1:].unflatten(1, (2, 3))
        color = c[:, :2].clamp(-1, 1).unsqueeze(1)
        offset = (affine[:, :, :2] * color).sum(2) + affine[:, :, 2]
        return gain(coeff[:, :1]), .12 * offset.tanh()


def color_state(hv, radius):
    # Same component and saturation clamps as AY's inverse. The direction fades
    # continuously at gray, where an angular difference would be undefined.
    xy = (hv.clamp(-1, 1) / radius.clamp_min(1.e-6)).clamp(-1, 1)
    length = torch.linalg.vector_norm(xy, dim=1, keepdim=True)
    return xy / (length + .05), length.clamp(max=1)


def relation(start, end):
    u, s = start
    v, t = end
    dot = (u * v).sum(1, keepdim=True)
    cross = u[:, :1] * v[:, 1:] - u[:, 1:] * v[:, :1]
    return t - s, dot, cross


@torch.no_grad()
def change_cues(hvi, coarse, detail, band, radius):
    """Summarize input -> coarse -> unmodified candidate, with no GT or feedback loop."""
    # Compare colors only after removing the I-dependent radius of each stage.
    source = hvi.float()
    c = coarse.float()
    d = detail.float()
    r = radius(c[:, 2:])
    a = color_state(source[:, :2], radius(source[:, 2:]))
    b = color_state(c[:, :2], r)
    f = color_state(c[:, :2] + d, r)
    ab, bf = relation(a, b), relation(b, f)
    repeated_drop = (-ab[0]).relu() * (-bf[0]).relu()
    q = region(torch.cat((source[:, 2:], c[:, 2:].clamp(0, 1), a[1], b[1],
                          *ab, *bf, repeated_drop), 1))
    # Coherent regional shifts have |mean(d)| close to mean(|d|). Oscillating
    # color corrections cancel, even when the average magnitude is large.
    total = region(torch.linalg.vector_norm(d, dim=1, keepdim=True))
    coherent = torch.linalg.vector_norm(band.float(), dim=1, keepdim=True)
    fraction = (coherent / (total + 1.e-5)).clamp(0, 1)
    return torch.cat((q, total, fraction), 1).to(hvi.dtype)


class SelectiveColor(nn.Module):
    def __init__(self, outputs=1):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(13, 32, 1), nn.SiLU(), ContextBlock(32))
        self.scene = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(32, 32, 1), nn.SiLU())
        self.output = zero_output(32, outputs)

    def logits(self, hvi, coarse, detail, band, radius):
        x = self.local(change_cues(hvi, coarse, detail, band, radius))
        return self.output(x + self.scene(x))

    def forward(self, hvi, coarse, detail, band, radius):
        return gain(self.logits(hvi, coarse, detail, band, radius)), None
