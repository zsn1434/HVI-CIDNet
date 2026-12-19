"""Share exposure and edge weights across two encoder and decoder scales."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg, bg_exposure
from experiments.bg_upgrade import directional_evidence
from experiments.runner import main

Edges = tuple[torch.Tensor, torch.Tensor]
ABLATIONS = ('no_observations', 'no_beta', 'no_heads')


class PropagationWeights(NamedTuple):
    chroma: Edges
    intensity: Edges


class DecoderGuide(NamedTuple):
    skip: tuple[torch.Tensor, torch.Tensor]
    weights: tuple[PropagationWeights, PropagationWeights] | None


def update_streams(hv, light, weights, strength):
    hv = hv.lerp(bg.diffuse(hv, weights.chroma), strength)
    light = light.lerp(bg.diffuse(light, weights.intensity), strength)
    return hv, light


class SymmetricExposureCIDNet(bg_exposure.ExposureCIDNet):
    def __init__(self):
        super().__init__()
        # Direct diffusion at both scales replaces the original quarter-scale projections.
        del self.analysis, self.propagated, self.half_strength, self.quarter_strength
        self.intensity_mix = nn.Parameter(torch.tensor(-1.))
        self.encoder_strength = nn.Parameter(torch.tensor(-2.))
        self.decoder_strength = nn.Parameter(torch.tensor(-3.))
        self.encoder_only = False
        self.propagate_features = True

    def direction_features(self, rgb, beta):
        return directional_evidence(rgb, beta)

    def half_to_quarter(self, hv, light, guide):
        if self.ablation == 'no_observations':
            deep_hv, deep_light, skip = self.down_to_quarter(hv, light)
            return deep_hv, deep_light, (DecoderGuide(skip, None), None)

        a, b = self.half_evidence(*guide)
        return self.encode_with_observations(hv, light, a, b, self.direction_features(*guide))

    def encode_with_observations(self, hv, light, a, b, directions):
        half_logits, quarter_logits = self.affinity(hv, light, a, b, directions)
        if not self.propagate_features:
            deep_hv, deep_light, skip = self.down_to_quarter(hv, light)
            return deep_hv, deep_light, (DecoderGuide(skip, None), (half_logits, quarter_logits))

        mix = self.intensity_mix.sigmoid()
        half_edges = bg.conductance(a, b, F.softplus(self.edge_scale))
        quarter_edges = self.propagation_weights(a, b)
        half = PropagationWeights(half_edges, tuple(edge.lerp(logits.sigmoid(), mix)
                                                   for edge, logits in zip(half_edges, half_logits)))
        quarter = PropagationWeights(quarter_edges, tuple(edge.lerp(logits.sigmoid(), mix)
                                                         for edge, logits in zip(quarter_edges, quarter_logits)))

        # Retain the original half-resolution feature pair for the standard skip.
        decoder_guide = DecoderGuide((hv, light), (half, quarter))
        strength = self.encoder_strength.sigmoid()
        half_hv, half_light = update_streams(hv, light, half, strength)
        deep_hv, deep_light, _ = self.down_to_quarter(half_hv, half_light)
        deep_hv, deep_light = update_streams(deep_hv, deep_light, quarter, strength)
        return deep_hv, deep_light, (decoder_guide, (half_logits, quarter_logits))

    def proposal(self, hv, light, half_skip, full_skip):
        if self.encoder_only or half_skip.weights is None:
            return super().proposal(hv, light, half_skip.skip, full_skip)

        half, quarter = half_skip.weights
        # The quarter-scale decoder and its skip fusion have already run.
        strength = self.decoder_strength.sigmoid()
        hv, light = update_streams(hv, light, quarter, strength)
        hv, light = self.up_to_half(hv, light, half_skip.skip)
        hv_next = self.HV_LCA6(hv, light)
        light_next = self.I_LCA6(light, hv)
        hv_next, light_next = update_streams(hv_next, light_next, half, strength)
        hv_skip, light_skip = full_skip
        return self.output_delta(self.HVD_block1(hv_next, hv_skip), self.ID_block1(light_next, light_skip))


def options(parser):
    parser.add_argument('--ablation', choices=ABLATIONS, help='Remove one full module')
    parser.add_argument('--encoder-only', action='store_true', help='Disable decoder propagation for comparison')
    parser.add_argument('--affinity-weight', type=float, default=0.01)
    parser.add_argument('--affinity-temperature', type=float, default=0.05)
    parser.add_argument('--region-mean-weight', type=float, default=0.1)
    parser.add_argument('--preclamp-i-weight', type=float, default=0.)


def configure(model, config):
    bg_exposure.validate_config(model, config)
    model.encoder_only = config['encoder_only']


if __name__ == '__main__':
    training = bg_exposure.ExposureTraining()
    main('bg_exposure_symmetric', SymmetricExposureCIDNet, training.backward, options, configure=configure,
         resume_keys=('ablation', 'encoder_only', 'affinity_weight', 'affinity_temperature', 'region_mean_weight',
                      'preclamp_i_weight'), train_dataset=ay.ContextCrops)
