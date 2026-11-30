"""AT: carry HVI predictions through the quarter, half and full decoder stages."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import AFBackbone, conv, resize, run


class ProgressiveCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        self.quarter_delta = nn.Sequential(conv(144, 64, 3), nn.SiLU(), conv(64, 3))
        self.half_delta = nn.Sequential(conv(72, 32, 3), nn.SiLU(), conv(32, 3))
        self.quarter_feedback = conv(6, 144, 3)
        self.half_feedback = conv(6, 72, 3)
        self.feedback = True

    def feed_back(self, hv, light, guide, residual, projection):
        if self.feedback:
            features = projection(torch.cat((guide, guide + residual), 1))
            color_update, light_update = features.chunk(2, 1)
            return hv + color_update, light + light_update
        return hv, light

    def decode(self, hvi, hv, light, half_skip, full_skip):
        guide = F.avg_pool2d(hvi, 4)
        residual = self.quarter_delta(torch.cat((hv, light), 1))
        hv, light = self.feed_back(hv, light, guide, residual, self.quarter_feedback)
        hv, light = self.up_to_half(hv, light, half_skip)

        guide = F.avg_pool2d(hvi, 2)
        residual = resize(residual, guide.shape[-2:]) + self.half_delta(torch.cat((hv, light), 1))
        residual = residual + self.coarse(torch.cat((guide, residual), 1))
        hv, light = self.feed_back(hv, light, guide, residual, self.half_feedback)
        hv, light = self.up_to_full(hv, light, full_skip)

        residual = resize(residual, hvi.shape[-2:]) + self.output_delta(hv, light)
        residual = residual + self.fine(torch.cat((hvi, residual), 1))
        return self.trans.PHVIT(hvi + residual)


def options(parser):
    parser.add_argument('--no-feedback', action='store_true')


def configure(model, config):
    model.feedback = not config['no_feedback']


if __name__ == '__main__':
    run('at', ProgressiveCIDNet, options, configure, ('no_feedback',))
