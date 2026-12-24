"""BG with observation-free, LCA-conditioned local intensity redistribution."""
import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg_brightness, bg_coarse_fine, coordinate_pyramid
from experiments.af_backbone import resize
from experiments.bg_coarse_fine import expand_blocks, fine_gradient_loss, intensity_adapter
from experiments.bg_texture import remove_block_mean
from experiments.runner import main

VARIANT = 'bg_local'
FLOOR = 1.e-6
LOSS_KEYS = ('coarse_loss_weight', 'fine_gradient_weight', 'region_mean_weight', 'preclamp_i_weight')
RESUME_KEYS = (*bg_brightness.COORDINATE_KEYS, 'local_mode', 'b_source', 'no_orthogonalization', *LOSS_KEYS)


def stable_dtype(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def local_basis(rgb, intensity, order, *, orthogonal=True, equal_weights=False):
    """Centred log intensity and the part of d(log I_beta)/d(beta) orthogonal to it."""
    rgb = stable_dtype(rgb)
    moment = bg_brightness.channel_moment(rgb, rgb.amax(1, keepdim=True), order, equal_weights=equal_weights)
    return centered_basis(intensity, moment.log() / order, orthogonal=orthogonal)


def centered_basis(intensity, response, *, orthogonal=True):
    light = remove_block_mean(stable_dtype(intensity).clamp_min(FLOOR).log())
    color = remove_block_mean(stable_dtype(response))
    if orthogonal:
        energy = F.avg_pool2d(light.square(), 2)
        cross = F.avg_pool2d(light * color, 2)
        # A constant brightness patch has no direction to project onto.
        slope = torch.where(energy > 1.e-8, cross / energy.clamp_min(1.e-8), 0.)
        color = color - expand_blocks(slope) * light
    return light, color


def redistribute(prior, scores):
    """Normalize over the four positions of each block, not over image or batch."""
    positive = F.pixel_unshuffle(stable_dtype(prior).clamp_min(FLOOR), 2)
    logits = positive.log() + F.pixel_unshuffle(stable_dtype(scores), 2)
    result = positive.sum(1, keepdim=True) * logits.softmax(dim=1)
    return F.pixel_shuffle(result, 2)


class LocalEstimate(NamedTuple):
    state: torch.Tensor
    draft: torch.Tensor
    coarse: torch.Tensor
    prior: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor


class LocalCIDNet(bg_brightness.PowerMeanCoordinate, coordinate_pyramid.CoordinatePyramid):
    """Use the plain backbone skips. No observation, affinity or propagation modules."""

    def __init__(self):
        super().__init__()
        # Retain the six active inputs of the split coarse adapter without its three view channels.
        self.coarse_guide = intensity_adapter(6)
        # The dense fine head now predicts H and V only. Both coefficient heads start at zero.
        self.fine[-1] = nn.Conv2d(self.fine[-1].in_channels, 2, 1)
        nn.init.zeros_(self.fine[-1].weight)
        nn.init.zeros_(self.fine[-1].bias)
        channels = self.I_LCA6.ffn.q.in_channels
        self.contrast_head = intensity_adapter(channels)
        self.color_head = intensity_adapter(channels)
        self.local_mode = 'joint'
        self.b_source = 'lca'
        self.orthogonal = True

    def coefficients(self, light, hv, message):
        # Use features immediately before the last exchange and the actual CAB response.
        a = self.contrast_head(light).tanh()
        source = {'lca': message, 'intensity': light, 'hvi': hv}[self.b_source]
        b = self.color_head(source).tanh()
        if self.local_mode in ('color-only', 'off'):
            a = torch.zeros_like(a)
        if self.local_mode in ('contrast-only', 'off'):
            b = torch.zeros_like(b)
        return a, b

    def local_basis(self, rgb, intensity):
        return local_basis(rgb, intensity, self.intensity_order, orthogonal=self.orthogonal,
                           equal_weights=self.equal_weights)

    def estimate(self, hvi, stem, beta, rgb, *, quarter_exchange=None, modulate=None):
        _, hv, light, half_skip, (hv0, light0) = self.encode_stages(
            hvi, stem, quarter_exchange=quarter_exchange, modulate=modulate)
        hv, light = self.up_to_half(hv, light, half_skip)
        hv_next = self.HV_LCA6(hv, light)
        light_next, message = self.I_LCA6(light, hv, return_message=True)
        if modulate is not None:
            # Keep the original CAB message for the local colour coefficient.
            light_next = modulate(light, light_next)
        return self.refine_local(hvi, rgb, (hv0, light0), (hv, light), (hv_next, light_next), message)

    def refine_local(self, hvi, rgb, skip, before, after, message):
        """Shared coarse correction and local redistribution after the last LCA."""
        hv0, light0 = skip
        hv, light = before
        hv_next, light_next = after
        a, b = self.coefficients(light, hv, message)
        proposal = self.output_delta(self.HVD_block1(hv_next, hv0), self.ID_block1(light_next, light0))
        chroma, draft = (hvi + proposal).split((2, 1), 1)

        # Same mean-preserving coarse correction as split_additive with no observations.
        pooled = F.avg_pool2d(torch.cat((hvi, proposal), 1), 2)
        coarse_hv, coarse = self.coarse(pooled).split((2, 1), 1)
        coarse = coarse + self.coarse_guide(pooled)
        size = draft.shape[-2:]
        prior = draft + (expand_blocks(coarse) + remove_block_mean(resize(coarse, size)))
        chroma = chroma + resize(coarse_hv, size)
        coarse_state = torch.cat((chroma, prior), 1)
        chroma = chroma + self.fine(torch.cat((hvi, coarse_state - hvi), 1))

        L, C = self.local_basis(rgb, hvi[:, 2:])
        scores = expand_blocks(a) * L + expand_blocks(b) * C
        intensity = redistribute(prior, scores)
        return LocalEstimate(torch.cat((chroma, intensity), 1), draft, coarse, prior, a, b)

    def predict_state(self, hvi, stem, beta, rgb):
        return self.estimate(hvi, stem, beta, rgb).state


def local_loss(model, est, beta, target, objective, args, *color_params):
    loss = sum(objective(model, model.decode_color(est.state, beta, *color_params), target))
    with torch.no_grad():
        target_i = model.target_intensity(target, beta.detach())
    return add_local_losses(loss, est, target_i, args)


def add_local_losses(loss, est, target_i, args):
    with torch.no_grad():
        coarse_target = F.avg_pool2d(target_i - est.draft, 2)
    if args.coarse_loss_weight:
        loss = loss + args.coarse_loss_weight * F.smooth_l1_loss(est.coarse, coarse_target, beta=0.05)
    if args.fine_gradient_weight:
        # The reference for the fine residual is the same positive prior used by redistribute.
        prior = est.prior.clamp_min(FLOOR)
        fine = est.state[:, 2:] - prior
        fine_target = remove_block_mean(target_i - prior.detach())
        loss = loss + args.fine_gradient_weight * fine_gradient_loss(fine, fine_target)
    if args.region_mean_weight:
        loss = loss + args.region_mean_weight * F.smooth_l1_loss(
            F.avg_pool2d(est.state[:, 2:], 4), F.avg_pool2d(target_i, 4), beta=0.05)
    if args.preclamp_i_weight:
        # Preserve a gradient even when the entire coarse proposal falls below the floor.
        loss = loss + args.preclamp_i_weight * F.smooth_l1_loss(est.prior, target_i)
    return loss


def backward(model, low, small, target, objective, args):
    hvi, stem, beta, rgb, *color_params = model.input_features(low, small)
    est = model.estimate(hvi, stem, beta, rgb)
    loss = local_loss(model, est, beta, target, objective, args, *color_params)
    loss.backward()
    return loss.detach()


def local_options(parser):
    bg_brightness.coordinate_options(parser, interpolations=('geometric',))
    correction_options(parser)


def correction_options(parser):
    parser.add_argument('--local-mode', choices=('joint', 'contrast-only', 'color-only', 'off'), default='joint')
    parser.add_argument('--b-source', choices=('lca', 'intensity', 'hvi'), default='lca',
                        help='Source for b only. The backbone always retains both LCA paths.')
    parser.add_argument('--no-orthogonalization', action='store_true', help='Use raw centered log(I_r/M)')
    parser.add_argument('--coarse-loss-weight', type=float, default=0.1)
    parser.add_argument('--fine-gradient-weight', type=float, default=0.05)
    parser.add_argument('--region-mean-weight', type=float, default=0.1)
    parser.add_argument('--preclamp-i-weight', type=float, default=0.)


def options(parser):
    local_options(parser)
    parser.add_argument('--init-bg', type=Path, help='Warm start from bg_coarse_fine, bg_brightness or bg_exposure_symmetric')


def configure(model, config):
    bg_brightness.configure_coordinate(model, config)
    configure_correction(model, config)


def configure_correction(model, config):
    for key in LOSS_KEYS:
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if config.get('init_bg') and (config.get('init') or config.get('resume')):
        raise ValueError('--init-bg is mutually exclusive with --init and --resume')
    model.local_mode = config['local_mode']
    model.b_source = config['b_source']
    model.orthogonal = not config['no_orthogonalization']


def initialize_from_bg(model, args):
    if args.init_bg is None:
        return
    checkpoint = torch.load(args.init_bg, map_location='cpu', weights_only=True)
    variant = checkpoint.get('variant')
    if variant not in (bg_coarse_fine.VARIANT, bg_brightness.VARIANT, 'bg_exposure_symmetric'):
        raise ValueError('--init-bg expects bg_coarse_fine, bg_brightness or bg_exposure_symmetric')
    old = checkpoint['model']
    # Drop obsolete observation weights. Require every shared tensor, including both chroma rows.
    shared = {}
    new_heads = ('contrast_head.', 'color_head.')
    if variant != bg_coarse_fine.VARIANT:
        new_heads += ('coarse_guide.',)
    for key in model.state_dict():
        if key.startswith(new_heads):
            continue
        if key not in old:
            raise ValueError(f'Incomplete {variant} checkpoint: missing {key}')
        value = old[key]
        if key in ('fine.2.weight', 'fine.2.bias'):
            value = value[:2]
        elif key == 'coarse_guide.0.weight':
            value = value[:, :6]
        shared[key] = value
    model.load_state_dict(shared, strict=False)
    print(f'Initialized {len(shared)} shared tensors from {variant}. Local coefficients start at zero.', flush=True)


if __name__ == '__main__':
    main(VARIANT, LocalCIDNet, backward, options, configure=configure, resume_keys=RESUME_KEYS,
         train_dataset=ay.ContextCrops, evaluation_predictor=bg_brightness.evaluation_predictor,
         prepare_train=initialize_from_bg)
