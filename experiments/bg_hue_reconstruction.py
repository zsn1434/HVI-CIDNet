"""Five end-to-end reconstruction experiments sharing the i2_hue_residual model."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments import bg_light_prior, runner
from experiments.af_backbone import resize
from experiments.bg_relation import Result
from experiments.hue_bilateral import BilateralMapping
from experiments.hue_frequency import FrequencyChroma
from experiments.hue_pyramid import MultiscaleExposure, ReconstructionStage

VARIANT = 'bg_hue_reconstruction'
BASE = 'i2_hue_residual'
GROUPS = ('multiscale_exposure', 'frequency_chroma', 'bilateral_mapping',
          'progressive_decoder', 'exposure_chroma')


class HueBaseCIDNet(bg_light_prior.LightPriorCIDNet):
    """I2 + Hue stem and the original additive heads, shared by both experiment families."""

    def __init__(self):
        super().__init__(BASE)

    def initialize_from_hue(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=True)
        group = ck.get('config', {}).get('group', ck.get('group'))
        if (ck.get('variant') != bg_light_prior.VARIANT or group != BASE
                or ck.get('group', group) != group):
            raise ValueError('Expected a bg_light_prior / i2_hue_residual checkpoint')
        # Reject missing, extra, or incompatible source tensors even if module
        # names happen to coincide with the new experiment.
        source = bg_light_prior.LightPriorCIDNet(BASE)
        source.load_state_dict(ck['model'], strict=True)
        self.load_state_dict(source.state_dict(), strict=False)


class ReconstructionCIDNet(HueBaseCIDNet):
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        # Keep the same initial weights in each single arm and the combined group.
        self.exposure = self.chroma = self.mapping = self.progressive = None
        if group in ('multiscale_exposure', 'exposure_chroma'):
            with torch.random.fork_rng(devices=[]):
                self.exposure = MultiscaleExposure()
        if group in ('frequency_chroma', 'exposure_chroma'):
            self.chroma = FrequencyChroma()
        if group == 'bilateral_mapping':
            self.mapping = BilateralMapping()
        if group == 'progressive_decoder':
            self.progressive = nn.ModuleList([
                ReconstructionStage(144, 80, first=True),
                ReconstructionStage(72, 64),
                ReconstructionStage(36, 40),
            ])

    def decoder_pyramid(self, hvi, stem):
        """Expose the post-exchange tensors without hooks or duplicate LCA passes."""
        hv0, hv, light = self.half_encoder(hvi, stem)
        hv, light, half_skip = self.down_to_quarter(hv, light)
        hv, light, hv_skip, i_skip = self.quarter_encoder(hv, light, hvi)
        deep = self.bottleneck(self.HVE_block3(hv), self.IE_block3(light))
        if self.progressive is not None:
            deep, state = self.progressive[0](deep, F.avg_pool2d(hvi, 8))

        # AFBackbone.quarter_decoder retains the original I_LCA5 bypass.
        quarter = self.quarter_decoder(self.HVD_block3(deep[0], hv_skip),
                                       self.ID_block3(deep[1], i_skip), hvi)
        if self.progressive is not None:
            quarter, state = self.progressive[1](quarter, F.avg_pool2d(hvi, 4), state)

        hv, light = self.up_to_half(*quarter, half_skip)
        half = self.HV_LCA6(hv, light), self.I_LCA6(light, hv)
        if self.progressive is not None:
            half, state = self.progressive[2](half, F.avg_pool2d(hvi, 2), state)

        proposal = self.output_delta(self.HVD_block1(half[0], hv0), self.ID_block1(half[1], stem))
        if self.progressive is not None:
            proposal = proposal + resize(state, hvi.shape[-2:])
        return proposal, (deep, quarter, half)

    def reconstruct(self, hvi, stem, beta, low):
        proposal, levels = self.decoder_pyramid(hvi, stem)
        quarter = levels[1]
        if self.mapping is not None:
            proposal = proposal + self.mapping(low, hvi[:, 2:], hvi + proposal, *quarter)

        coarse, _ = self.coarse_state(hvi, proposal, beta, low)
        hv, light = coarse.split((2, 1), 1)
        if self.exposure is not None:
            light = light + self.exposure(hvi[:, 2:], light, levels)
            coarse = torch.cat((hv, light), 1)

        # Preserve the trained observation slots and the original two-channel
        # detail head. Only the two chroma groups reinterpret its update.
        detail = self.fine(torch.cat((hvi, coarse - hvi), 1))
        if self.chroma is not None:
            detail = detail + self.chroma(hvi, coarse, detail, *quarter)
        return torch.cat((hv + detail, light), 1)

    def predict(self, hvi, stem, beta, low):
        state = self.reconstruct(hvi, stem, beta, low)
        return Result(self.decode_color(state, beta), beta, None, None)


def options(parser, groups=GROUPS):
    parser.add_argument('--group', choices=groups, help='Required for train. Inferred at eval.')
    parser.add_argument('--prior-weight', type=float, default=.01,
                        help='Original Hue relative contrast loss weight')
    parser.add_argument('--init-i2-hue', type=Path, help='Warm start from bg_light_prior / i2_hue_residual')


def setup_run(model, args, config, validation):
    if args.init_i2_hue:
        if args.command != 'train' or args.init or args.resume:
            raise ValueError('Use --init-i2-hue only on a fresh run without --init or --resume')
        model.initialize_from_hue(args.init_i2_hue)
        print(f'Initialized from {BASE}: {args.init_i2_hue}', flush=True)
    bg_light_prior.setup_run(model, args, config, validation)


if __name__ == '__main__':
    runner.main(VARIANT, ReconstructionCIDNet, bg_light_prior.backward, options,
                model_keys=('group',), resume_keys=('prior_weight',),
                setup_run=setup_run, after_epoch=bg_light_prior.after_epoch)
