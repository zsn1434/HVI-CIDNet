"""Matched I2 experiments: original additive heads, current-state-only heads and shared Hue."""
import math

import torch

from experiments import runner
from experiments.bg_hue_joint import HueJointCIDNet
from experiments.bg_unified import UnifiedCIDNet

VARIANT = 'bg_hue'
GROUPS = ('hue_joint', 'i2_no_obs', 'i2_additive')


class NoObservationCIDNet(UnifiedCIDNet):
    """Ablate both direct low-light references without discarding the current prediction."""

    def __init__(self):
        super().__init__('i2_additive')
        self.group = 'i2_no_obs'

    def correct(self, hvi, proposal):
        # Rebase [observation, residual] to [0, draft]. The parent's second
        # pair is then [0, coarse]. Preserve the draft's full gradient path.
        return super().correct(torch.zeros_like(hvi), hvi + proposal)


def build_model(group):
    if group == 'i2_no_obs':
        return NoObservationCIDNet()
    if group == 'hue_joint':
        return HueJointCIDNet()
    if group == 'i2_additive':
        return UnifiedCIDNet(group)
    raise ValueError(f'Unknown {VARIANT} group: {group}')


def options(parser):
    parser.add_argument('--group', choices=GROUPS, help='For eval the checkpoint provides the default.')
    parser.add_argument('--hue-weight', type=float, default=.01,
                        help='Relative lightness supervision, hue_joint only. Set to zero to disable.')


def setup_run(model, args, config, validation):
    if args.command == 'train':
        if not math.isfinite(args.hue_weight) or args.hue_weight < 0:
            raise ValueError('--hue-weight must be finite and nonnegative')
        if not any((args.l1_weight, args.ssim_weight, args.edge_weight, args.perceptual_weight)):
            raise ValueError('Enable a reconstruction loss, e.g. --l1-weight 1 when disabling VGG on Real')
    weight = config['hue_weight'] if model.group == 'hue_joint' else 0.
    print(f'{model.group}: I2, effective hue weight={weight}', flush=True)


def backward(model, low, target, objective, args):
    if model.group != 'hue_joint' or not args.hue_weight:
        return runner.standard_backward(model, low, target, objective, args)
    hvi, stem, cue = model.input_features(low)
    output = model.enhance(hvi, stem, cue)
    hue_loss = model.prior.auxiliary_loss(cue.features, low, target)
    loss = sum(objective(model, output, target)) + args.hue_weight * hue_loss
    loss.backward()
    model.hue_sum = model.hue_sum + hue_loss.detach() * low.size(0)
    model.hue_count += low.size(0)
    return loss.detach()


def after_epoch(model, args, epoch):
    if model.group != 'hue_joint' or not model.hue_count:
        return {}
    value = (model.hue_sum / model.hue_count).item()
    model.hue_sum, model.hue_count = 0., 0
    return {'hue_loss': value}


if __name__ == '__main__':
    runner.main(VARIANT, build_model, backward, options, model_keys=('group',),
                resume_keys=('hue_weight',), setup_run=setup_run, after_epoch=after_epoch)
