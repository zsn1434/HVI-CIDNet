"""Five BG Local variants isolating per-pixel intensity coordinates and their priors."""
import math

import torch
from torch import nn

from experiments import ay, bg_local
from experiments.beta_axis import (
    coordinates,
    gray_response,
    lookup,
    masked_error,
    response_error,
)
from experiments.bg_beta_data import BetaPairs
from experiments.runner import main

VARIANT = 'bg_beta'
SCHEMES = ('pixel', 'gray', 'context', 'hybrid', 'multi')
RESUME_KEYS = (*bg_local.RESUME_KEYS, 'scheme', 'gray_weight', 'pair_weight', 'gray_ref', 'exposure_source')


class BetaCIDNet(bg_local.LocalCIDNet):
    def __init__(self):
        super().__init__()
        self.scheme = 'pixel'
        self.beta_table = nn.Parameter(torch.zeros(8, 8, 8))

    def beta_map(self, rgb, small=None):
        local = lookup(self.beta_table, coordinates(rgb, context=self.scheme == 'context'))
        if self.scheme == 'hybrid':
            small = ay.thumbnail(rgb) if small is None else small
            prior = self.beta_out(self.beta_features(small))
        else:
            # Same initial logit as BG Local's zero-initialized prediction head.
            prior = -2.
        return (prior + local).sigmoid()

    def input_features(self, rgb, small=None):
        beta = self.beta_map(rgb, small)
        hvi = self.encode_color(rgb, beta)
        stem = self.encode_intensity_input(rgb, hvi[:, 2:])
        # The original decoder uses this exact input beta in the inverse transform.
        return hvi, stem, beta, rgb


def options(parser):
    bg_local.local_options(parser)
    parser.add_argument('--scheme', choices=SCHEMES, default='pixel')
    parser.add_argument('--gray-weight', type=float, default=.05,
                        help='Fixed-reference exposure loss, ignored in pixel')
    parser.add_argument('--gray-ref', choices=('mid', 'max', 'y'), default='mid')
    parser.add_argument('--pair-weight', type=float, default=.05, help='Cross-view residual loss in multi')
    parser.add_argument('--exposure-source', choices=('auto', 'real', 'synthetic'), default='auto',
                        help='Training only. auto uses a quantized darker copy when no sibling is available.')


def configure(model, config):
    bg_local.configure(model, config)
    if config['beta_mode'] != 'image' or config['intensity_order'] != 2. or config.get('shuffle_beta'):
        raise ValueError('bg_beta uses --intensity-order 2 and spatial beta. '
                         'Use --beta-mode image without --shuffle-beta.')
    if config['scheme'] not in SCHEMES:
        raise ValueError('Unknown beta experiment')
    for key in ('gray_weight', 'pair_weight'):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    model.scheme = config['scheme']
    # Preserve state_dict compatibility with --init-bg-local in all five runs.
    for module in (model.beta_features, model.beta_out):
        module.requires_grad_(model.scheme == 'hybrid')


def evaluation_predictor(model, pairs, device, args):
    if args.shuffle_beta:
        raise ValueError('--shuffle-beta expects scalar predictions and is unsupported for bg_beta')


class BetaTraining:
    def before_epoch(self, model, args, epoch):
        self.totals = None
        self.seen = 0

    def backward(self, model, low, small, target_small, other, other_small, real, target, objective, args):
        hvi, stem, beta, rgb = model.input_features(low, small)
        est = model.estimate(hvi, stem, beta, rgb)
        loss = bg_local.local_loss(model, est, beta, target, objective, args)
        gray = pair = fit_rate = pair_rate = loss.new_zeros(())
        if model.scheme != 'pixel':
            curve = gray_response(small, target_small)
            error, valid = response_error(low, target, beta, curve, args.gray_ref)
            fit_rate = curve.valid.float().mean()
            gray = masked_error(error, valid)
            if model.scheme == 'multi':
                # Only the coordinate estimator processes the second view; no second CIDNet pass.
                other_beta = model.beta_map(other, other_small)
                curve2 = gray_response(other_small, target_small)
                err2, valid2 = response_error(other, target, other_beta, curve2, args.gray_ref)
                paired = valid & valid2
                pair_rate = paired.float().mean()
                pair = masked_error(error - err2, paired)
                # If the partner lacks anchors, keep the primary supervision unchanged.
                gray = .5 * (gray + masked_error(torch.where(valid2, err2, error), valid | valid2))
            loss = loss + args.gray_weight * gray + args.pair_weight * pair
        loss.backward()
        with torch.no_grad():
            stats = torch.stack((beta.mean(), beta.std(dim=(2, 3), unbiased=False).mean(),
                                 gray, pair, fit_rate, pair_rate, real.float().mean())) * len(low)
            self.totals = stats if self.totals is None else self.totals + stats
            self.seen += len(low)
        return loss.detach()

    def after_epoch(self, model, args, epoch):
        names = ('beta_mean', 'beta_spatial_std', 'loss_gray', 'loss_pair',
                 'gray_fit_rate', 'pair_valid_fraction', 'real_pair_fraction')
        return dict(zip(names, (self.totals / self.seen).tolist()))


if __name__ == '__main__':
    training = BetaTraining()
    main(VARIANT, BetaCIDNet, training.backward, options, configure=configure,
         resume_keys=RESUME_KEYS, train_dataset=BetaPairs, evaluation_predictor=evaluation_predictor,
         init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet),
         before_epoch=training.before_epoch, after_epoch=training.after_epoch)
