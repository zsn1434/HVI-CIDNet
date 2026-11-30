"""AW: update intensity first and transport chroma in the HVI color coordinates."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import AFBackbone, conv, resize, run


def color_context():
    return nn.Sequential(conv(3, 48, 3), nn.SiLU(), conv(48, 48, 3),
                         nn.SiLU(), conv(48, 36))


class OrderedColorCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        self.half_intensity = conv(36, 1)
        self.half_color = color_context()
        self.full_color = color_context()
        self.chroma_mode = 'transport'

    def transport(self, color, old_light, new_light):
        if self.chroma_mode == 'learned':
            return color
        def radius(light):
            return (torch.sin(light.clamp(0, 1) * (math.pi / 2)) + 1e-8).pow(self.trans.density_k)

        old = radius(old_light)
        # Difference form preserves the identity even when the dark-region floor is active.
        return color + color * ((radius(new_light) - old) / old.clamp_min(0.1))

    def update(self, state, delta):
        light = state[:, 2:] + delta[:, 2:]
        color = self.transport(state[:, :2], state[:, 2:], light) + delta[:, :2]
        return torch.cat((color, light), 1)

    def ordered_state(self, hvi, hv, light, half_skip, full_skip):
        guide = F.avg_pool2d(hvi, 2)
        hv, light = self.up_to_half(hv, light, half_skip)
        proposal = torch.cat((self.HVD_block0(hv), self.half_intensity(light)), 1)
        delta = proposal + self.coarse(torch.cat((guide, proposal), 1))
        half_state = self.update(guide, delta)
        hv = hv + self.half_color(torch.cat((half_state[:, :2], delta[:, 2:]), 1))

        hv, light = self.up_to_full(hv, light, full_skip)
        state = hvi + resize(half_state - guide, hvi.shape[-2:])
        light_delta = self.ID_block0(light)
        new_light = state[:, 2:] + light_delta
        moved_color = self.transport(state[:, :2], state[:, 2:], new_light)
        hv = hv + self.full_color(torch.cat((moved_color, light_delta), 1))
        state = torch.cat((moved_color + self.HVD_block0(hv), new_light), 1)
        fine_delta = self.fine(torch.cat((hvi, state - hvi), 1))
        return self.update(state, fine_delta)

    def decode(self, hvi, hv, light, half_skip, full_skip):
        return self.trans.PHVIT(self.ordered_state(hvi, hv, light, half_skip, full_skip))


def options(parser):
    parser.add_argument('--chroma-mode', choices=('transport', 'learned'), default='transport')


def configure(model, config):
    model.chroma_mode = config['chroma_mode']


if __name__ == '__main__':
    run('aw', OrderedColorCIDNet, options, configure, ('chroma_mode',))
