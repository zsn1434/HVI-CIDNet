"""Paper-based SIR-HVINet DPCCA body with BG's I2 coordinate and additive heads.

Li et al., SIR-HVINet, https://doi.org/10.1145/3767308.3835753, Figs. 3, 5.
RGB-only experiment: the I2 front end replaces infrared synthesis and WIF.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments import bg_relation, runner

VARIANT = 'bg_sir_i2'
# Implementation choices for the three scales in Fig. 3.
WIDTHS = (16, 32, 64)
HEADS = (1, 2, 4)


class ChannelAttention(nn.Module):
    """Grouped cross-channel attention (Eq. 15), never an HW x HW matrix."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.query = nn.Conv2d(width, width, 1, bias=False)
        self.key_value = nn.Conv2d(width, 2 * width, 1, bias=False)
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1))
        self.project = nn.Conv2d(width, width, 1, bias=False)

    def forward(self, x, context):
        b, c, h, w = x.shape
        shape = (b, self.heads, self.dim, h * w)
        q = self.query(x).reshape(shape)
        k, v = self.key_value(context).chunk(2, dim=1)
        # As in CIDNet, normalize across pixels to control the logit scale
        # when switching between training crops and full resolution.
        q = F.normalize(q, dim=-1)
        k = F.normalize(k.reshape(shape), dim=-1)
        logits = (q @ k.transpose(-1, -2)) * (self.temperature / math.sqrt(self.dim))
        attended = logits.softmax(dim=-1) @ v.reshape(shape)
        return self.project(attended.reshape(b, c, h, w))


class FeatureChannelAggregation(nn.Module):
    """Compress both paths, query I from HV, then expand the message (Eqs. 16–18)."""
    def __init__(self, width, heads):
        super().__init__()

        def compress():
            return nn.Sequential(nn.Conv2d(width, width, 1, bias=False),
                                 nn.Conv2d(width, width, 2, stride=2, groups=width, bias=False))

        self.hv_compress = compress()
        self.i_compress = compress()
        self.attend = ChannelAttention(width, heads)
        self.expand = nn.Sequential(nn.Conv2d(width, 4 * width, 1, groups=width, bias=False),
                                    nn.PixelShuffle(2), nn.Conv2d(width, width, 1, bias=False))

    def forward(self, hv, light):
        return self.expand(self.attend(self.hv_compress(hv), self.i_compress(light)))


class AdaptiveBrightnessRefinement(nn.Module):
    """Independent residual alignments followed by multiplicative fusion (Eqs. 19–20)."""
    def __init__(self, width):
        super().__init__()

        def align():
            return nn.Sequential(nn.Conv2d(width, width, 1), nn.Conv2d(width, width, 3, padding=1),
                                 nn.Tanh())

        self.feature = align()
        self.guidance = align()
        self.project = nn.Conv2d(width, width, 1)

    def forward(self, x, guide):
        return self.project((x + self.feature(x)) * (guide + self.guidance(guide)))


class DPCCA(nn.Module):
    """One dual-path block. Both paths read the same incoming pair (Fig. 5)."""
    def __init__(self, width, heads):
        super().__init__()
        self.fca = FeatureChannelAggregation(width, heads)
        self.hv_refine = AdaptiveBrightnessRefinement(width)
        self.cross = ChannelAttention(width, heads)
        self.revisit = ChannelAttention(width, heads)
        self.i_refine = AdaptiveBrightnessRefinement(width)

    def forward(self, hv, light):
        color = self.hv_refine(hv + self.fca(hv, light), light)
        # The second CA takes keys/values from the ORIGINAL same-scale I.
        x = light + self.cross(light, hv)
        x = x + self.revisit(x, light)
        return color, light + self.i_refine(x, hv)


class ScaleChange(nn.Module):
    """Two independent Conv3x3 -> bilinear resize -> PReLU paths (Eqs. 11, 14)."""
    def __init__(self, inputs, outputs, scale):
        super().__init__()
        self.paths = nn.Sequential(
            nn.Conv2d(2 * inputs, 2 * outputs, 3, padding=1, groups=2, bias=False),
            nn.Upsample(scale_factor=scale, mode='bilinear', align_corners=False),
            nn.PReLU(2 * outputs),
        )

    def forward(self, hv, light):
        return self.paths(torch.cat((hv, light), dim=1)).chunk(2, dim=1)


class DecoderStage(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.exchange = DPCCA(width, heads)
        # Fuse each branch with its own encoder skip, including the deepest pair.
        self.skip = nn.Conv2d(4 * width, 2 * width, 1, groups=2, bias=False)

    def forward(self, hv, light, skip):
        color, intensity = self.exchange(hv, light)
        return self.skip(torch.cat((color, skip[0], intensity, skip[1]), dim=1)).chunk(2, dim=1)


class SIRI2Net(bg_relation.RelationCIDNet):
    """Replace the CIDNet body, leaving the I2 transform and additive restore() intact."""
    def __init__(self):
        super().__init__('i2_additive')

    def _build_backbone(self, channels, heads, norm):
        # Eq. 2 embeds H,V only in the color path. I has its own one-channel stem.
        self.HVE_block0 = nn.Conv2d(2, WIDTHS[0], 3, padding=1, bias=False)
        self.IE_block0 = nn.Conv2d(1, WIDTHS[0], 3, padding=1, bias=False)
        levels = list(zip(WIDTHS, HEADS))
        transitions = list(zip(WIDTHS, WIDTHS[1:]))
        self.encoder = nn.ModuleList(DPCCA(c, h) for c, h in levels)
        self.down = nn.ModuleList(ScaleChange(a, b, .5) for a, b in transitions)
        self.decoder = nn.ModuleList(DecoderStage(c, h) for c, h in reversed(levels))
        self.up = nn.ModuleList(ScaleChange(b, a, 2) for a, b in reversed(transitions))
        self.HVD_block0 = nn.Conv2d(WIDTHS[0], 2, 3, padding=1, bias=False)
        self.ID_block0 = nn.Conv2d(WIDTHS[0], 1, 3, padding=1, bias=False)

    def propose(self, hvi, stem):
        pair = self.HVE_block0(hvi[:, :2]), stem
        skips = []
        for level, block in enumerate(self.encoder):
            pair = block(*pair)
            skips.append(pair)
            if level < len(self.down):
                pair = self.down[level](*pair)
        for level, (block, skip) in enumerate(zip(self.decoder, reversed(skips))):
            pair = block(*pair, skip)
            if level < len(self.up):
                pair = self.up[level](*pair)
        return self.output_delta(*pair)

    def predict(self, hvi, stem, beta, low):
        return self.restore(hvi, self.propose(hvi, stem), beta, low)

    def forward(self, x):
        # The shared runner already pads to multiples of 8. Also support direct inference.
        h, w = x.shape[-2:]
        if h % 8 or w % 8:
            x = F.pad(x, (0, -w % 8, 0, -h % 8), mode='replicate')
        return super().forward(x)[..., :h, :w]


def setup_run(model, args, config, validation):
    if args.command == 'train':
        if args.init:
            raise ValueError('bg_sir_i2 has a different backbone. Train from scratch or use --resume.')
        if not any((args.l1_weight, args.ssim_weight, args.edge_weight, args.perceptual_weight)):
            raise ValueError('Enable a reconstruction loss, e.g. --l1-weight 1 when disabling VGG on Real')
    print(f'{VARIANT}: I2, DPCCA {WIDTHS}, additive coarse/fine, RGB input only', flush=True)


if __name__ == '__main__':
    runner.main(VARIANT, SIRI2Net, runner.standard_backward, setup_run=setup_run)
