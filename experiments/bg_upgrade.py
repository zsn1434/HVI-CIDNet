"""BG upgrades for directional propagation, skip reliability and coarse exposure."""
from functools import partial
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg
from experiments.af_backbone import conv, resize
from experiments.runner import main


class Guidance(NamedTuple):
    directions: tuple[torch.Tensor, torch.Tensor] | None
    common_intensity: torch.Tensor | None


def directional_pairs(coords):
    phases = F.pixel_unshuffle(coords, 2).unflatten(1, (coords.shape[1], 4))
    tl, tr, bl, br = phases.unbind(2)
    return ((tr - tl, br - bl), (bl - tl, br - tr))


def directional_evidence(rgb, beta, light_fn=bg.intensity):
    horizontal, vertical = (bg.common_contrast(first, second)
                            for first, second in directional_pairs(bg.coordinates(rgb, beta, light_fn)))
    return tuple(torch.cat((edge, F.avg_pool2d(edge, 3, 1, 1, count_include_pad=False)), 1)
                 for edge in (horizontal, vertical))


def common_intensity_edges(a, b):
    a, b = a[:, :1], b[:, :1]
    horizontal = bg.common_contrast(a[..., 1:] - a[..., :-1], b[..., 1:] - b[..., :-1])
    vertical = bg.common_contrast(a[..., 1:, :] - a[..., :-1, :], b[..., 1:, :] - b[..., :-1, :])
    return torch.cat((torch.maximum(F.pad(horizontal, (0, 1)), F.pad(horizontal, (1, 0))),
                      torch.maximum(F.pad(vertical, (0, 0, 0, 1)), F.pad(vertical, (0, 0, 1, 0)))), 1)


class SkipReliability(nn.Module):
    def __init__(self, guide_channels):
        super().__init__()
        self.score = nn.Sequential(conv(72 + guide_channels, 32), nn.SiLU(),
                                   nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
                                   nn.SiLU(), conv(32, 36))
        nn.init.zeros_(self.score[-1].weight)

    def forward(self, features, guide):
        mean = F.avg_pool2d(features, 3, 1, 1, count_include_pad=False)
        variation = F.avg_pool2d((features - mean).abs(), 3, 1, 1, count_include_pad=False)
        return self.score(torch.cat((features, variation, guide), 1))


class BGUpgrade(bg.AgreementCIDNet):
    def __init__(self, *, encoder=False, decoder=False, coarse=False):
        super().__init__()
        self.direction_gain = nn.Parameter(torch.full((2, 1, 6, 1, 1), -2.)) if encoder else None
        skip_channels = 18 if encoder else 6
        self.skip_reliability = nn.ModuleList([SkipReliability(skip_channels) for _ in range(2)]) if decoder else None
        self.blind_exposure = False
        self.exposure = None
        if coarse:
            exposure_channels = 11 if encoder else 7
            self.exposure = nn.Sequential(conv(exposure_channels, 32, 3), nn.SiLU(),
                                          nn.Conv2d(32, 32, 5, padding=4, dilation=2, groups=32, bias=False),
                                          nn.SiLU(), conv(32, 1))
            nn.init.zeros_(self.exposure[-1].weight)

    def half_evidence(self, rgb, beta):
        a, b = super().half_evidence(rgb, beta)
        directions = directional_evidence(rgb, beta) if self.direction_gain is not None else None
        common = common_intensity_edges(a, b) if self.exposure is not None else None
        return a, b, Guidance(directions, common)

    def propagation_weights(self, a, b, guidance):
        wx, wy = super().propagation_weights(a, b)
        if guidance.directions is not None:
            gain_x, gain_y = F.softplus(self.direction_gain).unbind(0)
            dx, dy = (F.avg_pool2d(edge, 2) for edge in guidance.directions)
            across_x = torch.maximum(dx[..., :-1], dx[..., 1:])
            across_y = torch.maximum(dy[..., :-1, :], dy[..., 1:, :])
            wx = wx * torch.exp(-(across_x * gain_x).sum(1, keepdim=True))
            wy = wy * torch.exp(-(across_y * gain_y).sum(1, keepdim=True))
        return wx, wy

    def skip_logits(self, shallow, prior, mean, disagreement, guidance):
        logits = super().skip_logits(shallow, prior, mean, disagreement)
        if self.skip_reliability is None:
            return logits
        if self.blind_skip:
            disagreement = torch.zeros_like(disagreement)
        guide = torch.cat((mean, disagreement, *(guidance.directions or ())), 1)
        shallow_hv, shallow_i = shallow.chunk(2, 1)
        prior_hv, prior_i = prior.chunk(2, 1)
        hv_score, i_score = self.skip_reliability
        adjustment_hv = hv_score(shallow_hv, guide) - hv_score(prior_hv, guide)
        adjustment_i = i_score(shallow_i, guide) - i_score(prior_i, guide)
        return logits + torch.cat((adjustment_hv, adjustment_i), 1)

    def restoration_state(self, hvi, hv, light, half_skip, full_skip):
        if self.exposure is None:
            return super().restoration_state(hvi, hv, light, half_skip, full_skip)
        _, _, mean, disagreement, guidance = half_skip
        proposal = self.proposal(hv, light, half_skip, full_skip)
        updated = self.coarse_residual(hvi, proposal)
        current = F.avg_pool2d(torch.cat((hvi[:, 2:], proposal[:, 2:], updated[:, 2:]), 1), 2)
        directional_light = tuple(edge[:, (0, 3)] for edge in (guidance.directions or ()))
        observations = torch.cat((mean[:, :1], disagreement[:, :1], guidance.common_intensity,
                                  *directional_light), 1)
        if self.blind_exposure:
            observations = torch.zeros_like(observations)
        adjustment = self.exposure(torch.cat((current, observations), 1))
        updated = torch.cat((updated[:, :2], updated[:, 2:] + resize(adjustment, hvi.shape[-2:])), 1)
        guide = hvi if self.use_input else torch.zeros_like(hvi)
        return hvi + (updated + self.fine(torch.cat((guide, updated), 1)))


def run_upgrade(name, *, encoder=False, decoder=False, coarse=False):
    def options(parser):
        bg.options(parser)
        if coarse:
            parser.add_argument('--blind-exposure', action='store_true',
                                help='Zero the observation inputs to the coarse exposure head')

    def configure(model, config):
        bg.configure(model, config)
        model.blind_exposure = config.get('blind_exposure', False)

    keys = (*bg.CONFIG_KEYS, 'blind_exposure') if coarse else bg.CONFIG_KEYS
    main(name, partial(BGUpgrade, encoder=encoder, decoder=decoder, coarse=coarse), bg.backward, options,
         configure=configure, resume_keys=keys, train_dataset=ay.ContextCrops,
         init_variant=('bg', bg.AgreementCIDNet))


if __name__ == '__main__':
    run_upgrade('bg_upgrade', encoder=True, decoder=True, coarse=True)
