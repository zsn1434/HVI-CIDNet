"""Full BG Response variants with scene rank, regional exposure and chromatic references."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg_local, bg_local_response, runner
from experiments.af_backbone import resize
from experiments.anchor_reference import GROUPS, color_reference, exposure_reference, regions, scene_cdf, scene_rank
from experiments.bg_coarse_fine import expand_blocks
from experiments.bg_texture import remove_block_mean

VARIANT = 'bg_anchor'


class AnchorCrops(ay.ContextCrops):
    def pack(self, low_crop, gt_crop, low, target, box):
        # The scene statistic uses all low pixels, even when the backbone sees a crop.
        return low_crop, scene_cdf(low[None])[0], gt_crop


def extend_conv(block, extra):
    """Keep the six pretrained state/reference columns, append zero-initialized cue columns."""
    old = block[0]
    new = nn.Conv2d(old.in_channels + extra, old.out_channels, old.kernel_size, padding=old.padding)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :old.in_channels].copy_(old.weight)
        new.bias.copy_(old.bias)
    block[0] = new


class AnchorCIDNet(bg_local_response.ResponseLocalCIDNet):
    def __init__(self, group='relative'):
        if group not in GROUPS:
            raise ValueError(f'Unknown anchor group: {group}')
        super().__init__()
        self.group = group
        # I2 is also the coordinate used by radius(), decode_color() and local_loss().
        self.beta_mode, self.fixed_beta = 'fixed', 1.
        del self.beta_features, self.beta_out
        self.rank_stem = nn.Conv2d(1, self.IE_block0[1].out_channels, 3, padding=1,
                                   padding_mode='replicate', bias=False)
        nn.init.zeros_(self.rank_stem.weight)
        extend_conv(self.coarse_guide, 1)
        extend_conv(self.fine, 3)
        self.epoch_stats = None

    def input_features(self, rgb, cdf=None):
        beta = rgb.new_ones((rgb.shape[0], 1, 1, 1))
        hvi = self.encode_color(rgb, beta)
        rank = scene_rank(rgb, cdf).to(rgb.dtype)
        stem = self.encode_intensity_input(rgb, hvi[:, 2:]) + self.rank_stem(rank)
        return hvi, stem, beta, rgb

    @torch.no_grad()
    def preview(self, state):
        # Use the same ungated decoder for training and evaluation. Evaluation gains
        # belong only to the returned RGB, never the reference used for correction.
        return regions(self.decode_color(state.float(), 1., apply_gates=False))

    def refine_local(self, hvi, rgb, skip, before, after, message):
        hv0, light0 = skip
        a, b = self.coefficients(before[1], before[0], message)
        proposal = self.output_delta(self.HVD_block1(after[0], hv0), self.ID_block1(after[1], light0))
        state = hvi + proposal
        chroma, draft = state.split((2, 1), dim=1)
        size = draft.shape[-2:]
        low = regions(rgb.detach())
        ref, gap = exposure_reference(self.group, low, regions(hvi.detach()),
                                      regions(state.detach()), self.preview(state))

        # The head sees the reference and the current draft relative to it. Passing
        # the old proposal instead would leak raw HVI through the residual.
        z = resize(ref, size).to(state.dtype)
        pooled = F.avg_pool2d(torch.cat((z, state - z), 1), 2)
        delta_hv, coarse = self.coarse(pooled).split((2, 1), 1)
        hint = resize(gap, pooled.shape[-2:]).to(pooled.dtype)
        coarse = coarse + self.coarse_guide(torch.cat((pooled, hint), 1))
        prior = draft + (expand_blocks(coarse) + remove_block_mean(resize(coarse, size)))
        chroma = chroma + resize(delta_hv, size)
        coarse_state = torch.cat((chroma, prior), 1)

        # The local redistribution is independent of the HV fine head. Compute it
        # first so the preview has exactly the brightness that will be decoded.
        light, color = self.local_basis(rgb, hvi[:, 2:])
        intensity = bg_local.redistribute(prior, expand_blocks(a) * light + expand_blocks(b) * color)
        preview = self.preview(torch.cat((chroma, intensity), 1))
        cue = color_reference(self.group, low, preview)
        # Keep local colour information exclusively in the explicit difference.
        mean_hv = hvi[:, :2].detach().mean((2, 3), keepdim=True)
        fine_ref = torch.cat((mean_hv.expand_as(chroma), z[:, 2:]), 1)
        fine_in = torch.cat((fine_ref, coarse_state - fine_ref, resize(cue, size).to(chroma.dtype)), 1)
        chroma = chroma + self.fine(fine_in)
        if self.training:
            n = low.shape[0]
            stats = torch.stack((gap.abs().mean(), cue.abs().mean(), gap.new_ones(()))) * n
            self.epoch_stats = stats if self.epoch_stats is None else self.epoch_stats + stats
        return bg_local.LocalEstimate(torch.cat((chroma, intensity), 1), draft, coarse, prior, a, b)


def initialize_response(model, args):
    if not args.init_response:
        return
    ckpt = torch.load(args.init_response, map_location='cpu', weights_only=True)
    if ckpt.get('variant') != bg_local_response.VARIANT:
        raise ValueError('--init-response expects a bg_local_response checkpoint')
    source = ckpt['model']
    state = model.state_dict()
    # Permit only the discarded beta predictor and the new rank projection.
    shared = {k for k in source if not k.startswith(('beta_features.', 'beta_out.'))}
    if shared != set(state) - {'rank_stem.weight'}:
        raise ValueError('Incomplete or incompatible Response checkpoint')
    for key in shared:
        if key in ('fine.0.weight', 'coarse_guide.0.weight'):
            if source[key].shape != state[key][:, :6].shape:
                raise ValueError(f'Unexpected Response shape for {key}')
            state[key][:, :6].copy_(source[key])
        else:
            state[key] = source[key]
    model.load_state_dict(state, strict=True)
    print('Loaded Response weights. Fixed I2 and compressed references are active immediately.', flush=True)


def options(parser):
    parser.add_argument('--group', choices=GROUPS)
    parser.add_argument('--init-response', type=Path, help='Initialize from a trained bg_local_response')
    parser.add_argument('--coarse-loss-weight', type=float, default=.1)
    parser.add_argument('--fine-gradient-weight', type=float, default=.05)
    parser.add_argument('--region-mean-weight', type=float, default=.1)
    parser.add_argument('--preclamp-i-weight', type=float, default=0.)


def setup_run(model, args, config, validation):
    if args.init_response and (args.command != 'train' or args.init or args.resume):
        raise ValueError('--init-response is only valid for fresh training without --init')
    if args.command == 'train':
        if any(not math.isfinite(config[k]) or config[k] < 0 for k in bg_local.LOSS_KEYS):
            raise ValueError('Local loss weights must be finite and nonnegative')
        if not any((args.l1_weight, args.ssim_weight, args.edge_weight, args.perceptual_weight)):
            raise ValueError('Use at least one RGB reconstruction loss, e.g. --l1-weight 1')
    print(f'BG Anchor {model.group}: I2 + scene rank, Response joint, regional coarse/fine', flush=True)


def after_epoch(model, args, epoch):
    gap, color, count = model.epoch_stats.tolist()
    model.epoch_stats = None
    return dict(anchor_rank_gap=gap / count, anchor_color_gap=color / count,
                rank_stem_norm=model.rank_stem.weight.detach().norm().item(),
                rank_guide_norm=model.coarse_guide[0].weight[:, 6:].detach().norm().item(),
                color_guide_norm=model.fine[0].weight[:, 6:].detach().norm().item())


if __name__ == '__main__':
    runner.main(VARIANT, AnchorCIDNet, bg_local.backward, options, setup_run=setup_run,
                model_keys=('group',), resume_keys=bg_local.LOSS_KEYS, train_dataset=AnchorCrops,
                prepare_train=initialize_response, after_epoch=after_epoch)
