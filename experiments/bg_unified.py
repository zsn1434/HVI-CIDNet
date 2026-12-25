"""Matched ablations for weighted RMS intensity and intensity-consistent HV correction."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, runner
from experiments.af_backbone import resize
from experiments.bg_coarse_fine import expand_blocks, intensity_adapter
from experiments.bg_texture import remove_block_mean

VARIANT = 'bg_unified'
DARK_FLOOR = 1. / 255.
MAX_GAIN = 4.


class Design(NamedTuple):
    i2: bool
    correction: bool
    transport: bool


GROUPS = {
    'i2_only':       Design(True,  False, False),
    'max_corrected': Design(False, True,  True),
    'unified':       Design(True,  True,  True),
    'max_only':      Design(False, False, False),
    'i2_additive':   Design(True,  True,  False),
}


class UnifiedCIDNet(ay.AdaptiveCoordinateCIDNet):
    """Use BG Local's plain skips and the same differentiable ray decoder in every group."""

    def __init__(self, group='unified'):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        self.design = GROUPS[group]
        # Fixed coordinates need neither a thumbnail nor a learned beta.
        del self.beta_features, self.beta_out
        self.beta_mode = 'fixed'
        if not self.design.correction:
            del self.coarse, self.fine
            return
        self.coarse_guide = intensity_adapter(6)
        # Keep the BG Local coarse I/HV heads. Fine correction only predicts H,V.
        self.fine[-1] = nn.Conv2d(self.fine[-1].in_channels, 2, 1)
        nn.init.zeros_(self.fine[-1].weight)
        nn.init.zeros_(self.fine[-1].bias)

    def intensity(self, rgb):
        if not self.design.i2:
            return rgb.amax(1, keepdim=True)
        # The zero branch also keeps the backward of sqrt finite at pure black.
        moment = ay.luma(rgb.square())
        positive = moment > 0
        return torch.where(positive, torch.where(positive, moment, 1.).sqrt(), 0.)

    def encode_light(self, rgb, peak, beta):
        return self.intensity(rgb) if self.design.i2 else peak

    def ray_scale(self, ray, beta):
        return self.intensity(ray)

    def input_features(self, rgb):
        # AY already re-expresses HV at the new radius and inverts the same ray.
        hvi = self.encode_color(rgb, None)
        return hvi, self.encode_intensity_input(rgb, hvi[:, 2:]), None

    def transport_chroma(self, chroma, draft_i, corrected_i):
        """Re-express the draft hue/saturation at the new intensity before adding residuals."""
        old = self.radius(draft_i.clamp_min(DARK_FLOOR))
        new = self.radius(corrected_i.clamp_min(DARK_FLOOR))
        gain = (new / old).clamp(max=MAX_GAIN)
        # Fade to identity below one code value. A draft may even be negative.
        confidence = (draft_i / DARK_FLOOR).clamp(0., 1.)
        return chroma * (1. + confidence * (gain - 1.))

    def correct(self, hvi, proposal):
        draft = hvi + proposal
        if not self.design.correction:
            return draft

        hv0, i0 = draft.split((2, 1), dim=1)
        pooled = F.avg_pool2d(torch.cat((hvi, proposal), dim=1), 2)
        delta_hv, delta_i = self.coarse(pooled).split((2, 1), dim=1)
        delta_i = delta_i + self.coarse_guide(pooled)
        size = i0.shape[-2:]
        # The mean update of each 2x2 region is exactly the coarse prediction.
        ic = i0 + (expand_blocks(delta_i) + remove_block_mean(resize(delta_i, size)))
        reference = self.transport_chroma(hv0, i0, ic) if self.design.transport else hv0
        hvc = reference + resize(delta_hv, size)
        coarse = torch.cat((hvc, ic), dim=1)
        detail = self.fine(torch.cat((hvi, coarse - hvi), dim=1))
        return torch.cat((hvc + detail, ic), dim=1)

    def restoration_state(self, hvi, hv, light, half_skip, full_skip):
        return self.correct(hvi, self.proposal(hv, light, half_skip, full_skip))


def options(parser):
    parser.add_argument('--group', choices=GROUPS,
                        help='Required for training. Evaluation defaults to the checkpoint group.')


def setup_run(model, args, config, validation):
    # Real uses VGG alone by default. Turning it off must not silently train on zero loss.
    if args.command == 'train' and not any((args.l1_weight, args.ssim_weight, args.edge_weight,
                                            args.perceptual_weight)):
        raise ValueError('Enable a reconstruction loss, e.g. --l1-weight 1 when disabling VGG on Real')
    print(f'{model.group}: {model.design}', flush=True)


if __name__ == '__main__':
    runner.main(VARIANT, UnifiedCIDNet, runner.standard_backward, options,
                model_keys=('group',), setup_run=setup_run)
