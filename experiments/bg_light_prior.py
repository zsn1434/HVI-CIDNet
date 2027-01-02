"""Controlled I-stem experiments on the unmodified BG additive restoration path."""
import math

import torch
from torch import nn

from experiments import bg_relation, runner
from experiments.bg_light_cues import INPUT_CHANNELS, PRIOR_CHANNELS, LightPrior
from experiments.bg_light_fixed import gray_map

VARIANT = 'bg_light_prior'
INJECTIONS = ('replace', 'concat', 'residual')
BASELINES = {'max_base': 'max_additive', 'y_base': 'y_additive', 'i2_base': 'i2_additive'}
PRIOR_GROUPS = {
    f'{kind}_{method}': ('max_additive', kind, method)
    for kind in INPUT_CHANNELS for method in INJECTIONS
}
PRIOR_GROUPS['i2_hue_residual'] = ('i2_additive', 'hue', 'residual')
GROUPS = (*BASELINES, *PRIOR_GROUPS)


class GrayPairs(runner.Pairs):
    """Compute OpenCV gray on the exact augmented input in the data worker."""
    def __getitem__(self, index):
        low, target = super().__getitem__(index)
        return low, gray_map(low[None])[0], target


def train_pairs(args):
    dataset = GrayPairs if args.group.startswith('gray_') else runner.Pairs
    return dataset(args.train_dir, args.crop, full_image_training=args.crop == 0)


class LightPriorCIDNet(bg_relation.RelationCIDNet):
    """Use one coordinate for HVI, both correction heads and the inverse transform."""
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        if group in BASELINES:
            base, kind, injection = BASELINES[group], None, None
        else:
            base, kind, injection = PRIOR_GROUPS[group]
        super().__init__(base)
        self.group = group
        self.prior = None
        self.injection = injection
        if kind is None:
            return

        self.prior = LightPrior(kind)
        original = self.IE_block0[1]
        width = original.out_channels
        if self.injection == 'concat':
            # Preserve the initial MaxRGB kernel and keep every new channel trainable.
            wide = nn.Conv2d(1 + PRIOR_CHANNELS, width, original.kernel_size, bias=False)
            with torch.no_grad():
                wide.weight.zero_()
                wide.weight[:, :1].copy_(original.weight)
            self.IE_block0[1] = wide
        else:
            # Similar budgets to the 8 extra 3x3x36 kernels in concat.
            if self.injection == 'replace':
                first = nn.Conv2d(1 + PRIOR_CHANNELS, 32, 3, padding=1, padding_mode='replicate')
                output = 1
            else:
                first = nn.Conv2d(width + PRIOR_CHANNELS, 32, 1)
                output = width
            self.fusion = nn.Sequential(first, nn.SiLU(), nn.Conv2d(32, output, 1))
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        # The shared runner accepts original CIDNet --init weights with strict=False.
        # Resume/eval use strict loading and must never silently resize a checkpoint.
        key = 'IE_block0.1.weight'
        if not strict and self.injection == 'concat' and key in state_dict and state_dict[key].size(1) == 1:
            state_dict = state_dict.copy()
            w = state_dict[key]
            state_dict[key] = torch.cat((w, w.new_zeros(w.size(0), PRIOR_CHANNELS, *w.shape[2:])), 1)
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def with_prior(self, rgb, gray=None):
        if self.prior is None:
            return super().input_features(rgb), None
        hvi = self.encode_color(rgb, None)
        intensity = hvi[:, 2:]
        features = self.prior(rgb, gray)
        if self.injection == 'replace':
            delta = self.fusion(torch.cat((intensity, features), 1))
            # Predict a bounded relative correction. A black input cannot be lit by a bias.
            light = (intensity * (1. + delta.tanh())).clamp(0., 1.)
            stem = self.encode_intensity_input(rgb, light)
        elif self.injection == 'concat':
            stem = self.encode_intensity_input(rgb, torch.cat((intensity, features), 1))
        else:
            stem = self.encode_intensity_input(rgb, intensity)
            stem = stem + self.fusion(torch.cat((stem, features), 1))
        return (hvi, stem, None, rgb), features

    def input_features(self, rgb):
        return self.with_prior(rgb)[0]


def training_loss(model, low, features, output, target, objective, options):
    loss = sum(objective(model, output, target))
    if options.prior_weight and model.prior is not None and model.prior.readout is not None:
        aux = model.prior.auxiliary_loss(features, low, target)
        loss = loss + options.prior_weight * aux
        bg_relation.accumulate(model.epoch_stats, {
            'prior': torch.stack((aux.detach() * low.size(0), aux.new_tensor(low.size(0))))
        })
    return loss


def backward(model, low, *args):
    *gray, target, objective, options = args
    inputs, features = model.with_prior(low, *gray)
    output = model.enhance(*inputs)
    loss = training_loss(model, low, features, output, target, objective, options)
    loss.backward()
    return loss.detach()


def after_epoch(model, args, epoch):
    stats = model.epoch_stats.pop('prior', None)
    return {} if stats is None else {'prior_loss': (stats[0] / stats[1]).item()}


def options(parser):
    parser.add_argument('--group', choices=GROUPS, help='Required for training. Inferred from checkpoint for eval.')
    parser.add_argument('--prior-weight', type=float, default=.01,
                        help='Training weight of Hue/Boundary relative contrast supervision. Zero disables it.')


def setup_run(model, args, config, validation):
    if args.command == 'train':
        if not math.isfinite(args.prior_weight) or args.prior_weight < 0:
            raise ValueError('--prior-weight must be finite and nonnegative')
        if not any((args.l1_weight, args.ssim_weight, args.edge_weight, args.perceptual_weight)):
            raise ValueError('Enable a reconstruction loss, e.g. --l1-weight 1 when disabling VGG on Real')
    uses_target = model.prior is not None and model.prior.readout is not None
    weight = config['prior_weight'] if uses_target else 0.
    print(f'{model.group}: coordinate={model.design.coordinate}, training prior weight={weight}', flush=True)


if __name__ == '__main__':
    runner.main(VARIANT, LightPriorCIDNet, backward, options, model_keys=('group',),
                resume_keys=('prior_weight',), train_dataset=train_pairs, setup_run=setup_run,
                after_epoch=after_epoch)
