"""Two V4 fine-stage variants: local color only, or brighter MaxRGB matches.

The I2 backbone, LCA, coarse and original fine heads are shared. The additional
head reads colors BEFORE fine correction and updates only the two HV channels.
"""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments import runner
from experiments.af_backbone import resize
from experiments.bg_coarse_fine import expand_blocks
from experiments.bg_dual_structure import DualStructureCIDNet, VARIANT as V4
from experiments.bg_texture import remove_block_mean

VARIANT = 'bg_v4_chroma'
GROUPS = ('own', 'A_max')
SIDE = 10


def _cells(x):
    """Four 5x5 means per 10x10 region, in raster order. B,N,4,3."""
    h, w = x.shape[-2:]
    dh, dw = -h % SIDE, -w % SIDE
    if dh or dw:
        x = F.pad(x, (0, dw, 0, dh), mode='replicate')
    y = F.avg_pool2d(x, SIDE // 2, SIDE // 2)
    b, _, hh, ww = y.shape
    return y.reshape(b, 3, hh // 2, 2, ww // 2, 2).permute(0, 2, 4, 3, 5, 1).reshape(b, -1, 4, 3)


def _i2(rgb):
    # Norm has a finite backward at zero, including a completely black draft.
    factors = rgb.new_tensor([math.sqrt(v) for v in (.299, .587, .114)])
    return torch.linalg.vector_norm(rgb * factors, dim=-1)


def _fraction(rgb):
    return rgb / rgb.sum(-1, keepdim=True).clamp_min(1e-6)


def _texture(values):
    mean = values.mean(-1, keepdim=True)
    return ((values - mean) / (mean + 2. / 255)).clamp(-1., 1.)


def _take(x, indices):
    batch = torch.arange(x.shape[0], device=x.device)[:, None, None]
    return x[batch, indices]


@torch.no_grad()
def retrieve(low_mean, texture, width):
    """Same-image top 4. Use low RGB only to choose candidates and weights.

    Chunk the query axis to limit peak memory. All-masked rows have zero
    weight, even if the image is one region wide or contains no bright patch.
    """
    b, n, _ = low_mean.shape
    peak = low_mean.amax(-1)
    color = _fraction(low_mean)
    z = torch.arange(n, device=peak.device)
    grid = torch.stack((z // width, z % width), -1).float()
    desc = torch.cat((color / .065, texture / .6, grid.expand(b, -1, -1) / 20.), -1)
    sq = desc.square().sum(-1)
    limit = (1.25 * peak + 2. / 255).clamp_min(6. / 255)
    chunks = []
    # Limit a B x queries x N temporary to roughly two million values.
    step = max(1, min(320, 2_000_000 // (b * n)))
    for start in range(0, n, step):
        s = slice(start, start + step)
        d = sq[:, s, None] + sq[:, None, :] - 2 * torch.bmm(desc[:, s], desc.transpose(1, 2))
        nearby = (grid[s, None] - grid[None]).square().sum(-1) < 4
        invalid = (peak[:, None] < limit[:, s, None]) | (peak[:, None] >= .98) | nearby
        d.masked_fill_(invalid, 1e6)
        chunks.append(d.topk(min(4, n), largest=False, sorted=True))
    dist = torch.cat([t.values for t in chunks], 1).clamp_min_(0.)
    idx = torch.cat([t.indices for t in chunks], 1)
    p = (-.5 * (dist - dist[..., :1])).exp() * (dist < 1e5)
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-8)
    low_colors = _take(color, idx)
    mean = (p[..., None] * low_colors).sum(-2)
    variance = (p * (low_colors - mean.unsqueeze(-2)).square().sum(-1)).sum(-1)
    confidence = (-.5 * (dist[..., 0] + variance / .05**2)).exp()
    confidence = confidence * ((peak * 255 - 1.) / 4).clamp(0., 1.)
    confidence = torch.where(confidence >= .2, confidence, 0.)
    ref_light = (p * _take(peak, idx)).sum(-1)
    log_gap = ((ref_light + 1./255) / (peak + 1./255)).log()
    return idx, p, confidence, log_gap


def chroma_maps(low, coarse_rgb, group):
    """15 input channels and one amplitude mask, compatible with the pilot."""
    if group not in GROUPS:
        raise ValueError(f'Unknown group {group}')
    if low.shape != coarse_rgb.shape or low.ndim != 4 or low.shape[1] != 3:
        raise ValueError('Expected paired Bx3xHxW tensors of the same shape')
    b, _, h, w = low.shape
    gh, gw = (h + SIDE - 1) // SIDE, (w + SIDE - 1) // SIDE
    # Match distances require FP32 even under mixed precision.
    with torch.autocast(device_type=low.device.type, enabled=False):
        cells = _cells(low.float())
        obs = cells.mean(-2)
        light = _i2(obs)
        coarse = _cells(coarse_rgb.float()).mean(-2)
        local = _fraction(coarse)
        if group == 'own':
            texture = _texture(_i2(cells))
            confidence = ((light * 255 - 1.) / 4).clamp(0., 1.)
            gap = spread = torch.zeros_like(light)
            ref = local  # Placeholder for the second color slot; no search.
        else:
            texture = _texture(cells.amax(-1))
            ids, p, confidence, gap = retrieve(obs, texture, gw)
            candidates = _take(local, ids)
            ref = (p[..., None] * candidates).sum(-2)
            centered = (candidates - ref.unsqueeze(-2)) * p.sqrt().unsqueeze(-1)
            spread = torch.linalg.vector_norm(centered.flatten(-2), dim=-1)
        stats = torch.stack((30 * spread, confidence, gap, 12 * light,
                             _i2(coarse), 5 * texture.std(-1, unbiased=False)), -1)
        cues = torch.cat((12 * (local - 1/3), 12 * (ref - 1/3),
                          30 * (ref - local), stats), -1).clamp(-4., 4.)
        mask = confidence / (1. + (light * 255 / 15).square())
        x = torch.cat((cues, mask[..., None]), -1)
    return x.view(b, gh, gw, 16).permute(0, 3, 1, 2).contiguous()


class ChromaHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(15, 24, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(24, 16, 1), nn.SiLU(), nn.Conv2d(16, 3, 1))
        nn.init.zeros_(self.cnn[-1].weight)
        nn.init.zeros_(self.cnn[-1].bias)

    def forward(self, maps):
        raw = self.cnn(maps[:, :15].to(self.cnn[0].weight.dtype))
        return .10 * raw[:, :2].tanh() * raw[:, 2:].sigmoid() * maps[:, 15:]


class ChromaCIDNet(DualStructureCIDNet):
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown group {group}')
        super().__init__()
        self.group = group
        self.chroma = ChromaHead()

    def coarse_state(self, draft):
        # Mirror i2_no_obs -> i2_additive. Keep both original heads' observation
        # slots zero and expose the pre-fine state without any mutable hooks.
        size = draft.shape[-2:]
        pooled = F.avg_pool2d(torch.cat((torch.zeros_like(draft), draft), 1), 2)
        dhv, di = self.coarse(pooled).split((2, 1), 1)
        di = di + self.coarse_guide(pooled)
        ic = draft[:, 2:] + (expand_blocks(di) + remove_block_mean(resize(di, size)))
        return torch.cat((draft[:, :2] + resize(dhv, size), ic), 1)

    def color_state(self, low, coarse):
        base_detail = self.fine(torch.cat((torch.zeros_like(coarse), coarse), 1))
        # Bypass evaluation-only saturation/exposure gains on internal colors.
        coarse_rgb = self.decode_color(coarse, None, apply_gates=False)
        maps = chroma_maps(low, coarse_rgb, self.group)
        # Upsample on the padded grid, then crop. Resizing a 26x26 grid
        # directly to 256 pixels would progressively shift the cell centers.
        h, w = coarse.shape[-2:]
        padded = (maps.size(-2) * SIDE, maps.size(-1) * SIDE)
        delta = resize(self.chroma(maps), padded)[..., :h, :w]
        ic = coarse[:, 2:]
        hv = (coarse[:, :2] + base_detail) + delta * self.radius(ic)
        return torch.cat((hv, ic), 1)

    def forward(self, rgb):
        hvi, stem, hv_stem = self.input_features(rgb)
        _, hv, light, half, full = self.encode_stages(hvi, stem, hv_stem=hv_stem)
        draft = hvi + self.proposal(hv, light, half, full)
        state = self.color_state(rgb, self.coarse_state(draft))
        return self.decode_color(state, None)

    def initialize(self, *, v4=None, no_obs=None):
        if (v4 is None) == (no_obs is None):
            raise ValueError('Choose one warm start')
        source = DualStructureCIDNet()
        if no_obs is not None:
            source.initialize_from_no_obs(no_obs)
        else:
            ck = torch.load(v4, map_location='cpu', weights_only=True)
            if ck.get('variant') != V4:
                raise ValueError('Expected a full bg_dual_structure checkpoint')
            source.load_state_dict(ck['model'], strict=True)
        state = source.state_dict()
        state.update({'chroma.' + k: v for k, v in self.chroma.state_dict().items()})
        self.load_state_dict(state, strict=True)

    def initialize_from_no_obs(self, path):
        self.initialize(no_obs=path)


def options(parser):
    parser.add_argument('--group', choices=GROUPS)
    warm = parser.add_mutually_exclusive_group()
    warm.add_argument('--init-v4', type=Path, help='Full bg_dual_structure checkpoint')
    warm.add_argument('--init-i2-no-obs', type=Path, help='Full bg_hue / i2_no_obs checkpoint')


def setup_run(model, args, config, validation):
    warm = args.init_v4 or args.init_i2_no_obs
    if args.init or (warm and (args.resume or args.command != 'train')):
        raise ValueError('Use one warm start only on a new train run')
    if args.command == 'train' and not any((args.l1_weight, args.edge_weight,
                                             args.ssim_weight, args.perceptual_weight)):
        raise ValueError('Enable a reconstruction loss')
    if warm:
        model.initialize(v4=args.init_v4, no_obs=args.init_i2_no_obs)
        print(f'Initialized from {warm}')


if __name__ == '__main__':
    runner.main(VARIANT, ChromaCIDNet, runner.standard_backward, options,
                model_keys=('group',), setup_run=setup_run)
