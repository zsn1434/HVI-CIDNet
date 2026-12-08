"""Coordinate the regional component of BG Exposure's final intensity correction."""
import math

import torch
from torch.nn import functional as F

from experiments import ay, bg
from experiments.bg_exposure import ExposureCIDNet, affinity_loss
from experiments.runner import main

REGION_SIZE = 4


def regional_shift(correction, weights, strength):
    regional_mean = F.avg_pool2d(correction, REGION_SIZE)
    shift = strength * (bg.diffuse(regional_mean, weights) - regional_mean)
    return F.interpolate(shift, scale_factor=REGION_SIZE, mode='nearest')


class RegionalExposureCIDNet(ExposureCIDNet):
    def __init__(self):
        super().__init__()
        self.regional_strength = 0.25

    def half_to_quarter(self, hv, light, guide):
        return self._encode_exposure(hv, light, guide)

    def restore_with_proposal(self, hvi, hv, light, half_skip, full_skip):
        skip, (half_logits, _), light_weights = half_skip
        proposal, coarse, fine = self._corrections(hvi, hv, light, skip, full_skip, half_logits)
        state = hvi + ((proposal + coarse) + fine)
        if self.regional_strength:
            total_correction = coarse[:, 2:3] + fine[:, 2:3]
            shift = regional_shift(total_correction, light_weights, self.regional_strength)
            state = torch.cat((state[:, :2], state[:, 2:3] + shift), dim=1)
        return state, proposal

    def restoration_state(self, hvi, hv, light, half_skip, full_skip):
        state, _ = self.restore_with_proposal(hvi, hv, light, half_skip, full_skip)
        return state


def backward(model, low, small, target, objective, args):
    hvi, stem, beta, rgb = model.input_features(low, small)
    stages = model.encode_stages(hvi, stem, skip_guide=(rgb, beta))
    _, logits, _ = stages[3]
    state, proposal = model.restore_with_proposal(*stages)
    loss = sum(objective(model, model.decode_color(state, beta), target))

    target_light = bg.intensity(target, beta.detach())
    # Supervise affinities with the remaining correction from the current proposal.
    # Detach the proposal so this loss cannot change its own labels.
    proposal_light = (hvi[:, 2:3] + proposal[:, 2:3]).detach()
    correction = target_light - proposal_light
    loss = loss + args.affinity_weight * affinity_loss(logits, correction, args.affinity_temperature)
    predicted_mean = F.avg_pool2d(state[:, 2:3], REGION_SIZE)
    target_mean = F.avg_pool2d(target_light, REGION_SIZE)
    loss = loss + args.region_mean_weight * F.smooth_l1_loss(predicted_mean, target_mean, beta=0.05)
    if args.preclamp_i_weight:
        loss = loss + args.preclamp_i_weight * F.smooth_l1_loss(state[:, 2:3], target_light)
    loss.backward()
    return loss.detach()


def options(parser):
    parser.add_argument('--regional-strength', type=float, default=0.25,
                        help='Strength of the final regional diffusion; 0 disables the update')
    parser.add_argument('--region-mean-weight', type=float, default=0.1,
                        help='Weight of the 4x4 mean intensity loss before RGB decoding')
    parser.add_argument('--affinity-weight', type=float, default=0.01)
    parser.add_argument('--affinity-temperature', type=float, default=0.05)
    parser.add_argument('--preclamp-i-weight', type=float, default=0.)


CONFIG_KEYS = ('regional_strength', 'region_mean_weight', 'affinity_weight',
               'affinity_temperature', 'preclamp_i_weight')


def configure(model, config):
    for key in CONFIG_KEYS:
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if config['regional_strength'] > 1.:
        raise ValueError('regional_strength must be at most 1')
    if config['affinity_temperature'] == 0.:
        raise ValueError('affinity_temperature must be positive')
    model.regional_strength = config['regional_strength']


if __name__ == '__main__':
    main('bg_regional', RegionalExposureCIDNet, backward, options, configure=configure,
         resume_keys=CONFIG_KEYS, train_dataset=ay.ContextCrops)
