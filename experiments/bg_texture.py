"""Restore zero-mean texture after BG Upgrade's half-resolution skip fusion."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg
from experiments.bg_upgrade import BGUpgrade
from experiments.runner import main


def remove_block_mean(features):
    # BG's inputs are padded to multiples of eight, so the half-resolution grid is even.
    mean = F.avg_pool2d(features, 2)
    return features - F.interpolate(mean, scale_factor=2, mode='nearest')


class TextureRecovery(nn.Module):
    def __init__(self, guide_channels):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(guide_channels + 1, 24, 3, padding=1),
                                  nn.SiLU(), nn.Conv2d(24, 36, 1))
        self.strength = nn.Parameter(torch.zeros(()))

    def forward(self, shallow, fused, guide):
        detail = remove_block_mean(shallow - fused)
        magnitude = detail.abs().mean(1, keepdim=True)
        keep = self.gate(torch.cat((magnitude, guide), 1)).sigmoid()
        return fused + self.strength.tanh() * remove_block_mean(keep * detail)


class BGTexture(BGUpgrade):
    def __init__(self, *, chroma=False):
        super().__init__(encoder=True, decoder=True, coarse=True)
        self.intensity_texture = TextureRecovery(5)
        self.chroma_texture = TextureRecovery(10) if chroma else None
        self.texture_enabled = True

    def refine_skip(self, shallow, fused, disagreement, guidance):
        if not self.texture_enabled:
            return fused
        if self.blind_skip:
            disagreement = torch.zeros_like(disagreement)
        shallow_hv, shallow_i = shallow.chunk(2, 1)
        fused_hv, fused_i = fused.chunk(2, 1)
        dx, dy = guidance.directions
        i_guide = torch.cat((disagreement[:, :1], dx[:, (0, 3)], dy[:, (0, 3)]), 1)
        fused_i = self.intensity_texture(shallow_i, fused_i, i_guide)
        if self.chroma_texture is not None:
            hv_guide = torch.cat((disagreement[:, 1:], dx[:, (1, 2, 4, 5)], dy[:, (1, 2, 4, 5)]), 1)
            fused_hv = self.chroma_texture(shallow_hv, fused_hv, hv_guide)
        return torch.cat((fused_hv, fused_i), 1)


def options(parser):
    bg.options(parser)
    parser.add_argument('--blind-exposure', action='store_true',
                        help='Zero the observation inputs to the coarse exposure head')
    parser.add_argument('--disable-texture', action='store_true',
                        help='Train a matched control with the BG Upgrade skip fusion')


def configure(model, config):
    bg.configure(model, config)
    model.blind_exposure = config['blind_exposure']
    model.texture_enabled = not config['disable_texture']


def run(name, *, chroma=False):
    main(name, partial(BGTexture, chroma=chroma), bg.backward, options, configure=configure,
         resume_keys=(*bg.CONFIG_KEYS, 'blind_exposure', 'disable_texture'),
         train_dataset=ay.ContextCrops,
         init_variant=('bg_upgrade', partial(BGUpgrade, encoder=True, decoder=True, coarse=True)))


if __name__ == '__main__':
    run('bg_texture')
