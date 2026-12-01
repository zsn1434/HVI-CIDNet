"""AV: paired analysis/synthesis in both half-to-quarter-resolution skip paths."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import AFBackbone, conv, run
from experiments.g import haar


class LiftingSkip(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(conv(36, 48, 3), nn.SiLU(), conv(48, 108))
        self.update = nn.Sequential(conv(108, 48), nn.SiLU(), conv(48, 36, 3))
        self.down = conv(36, 72)
        self.low_delta = conv(72, 36)
        self.detail_delta = nn.Sequential(conv(144, 32), nn.SiLU(), conv(32, 32, 3),
                                          nn.SiLU(), conv(32, 108))
        nn.init.zeros_(self.detail_delta[-1].weight)
        self.mode = 'learned'

    def analyze(self, features):
        pixels = F.pixel_unshuffle(features, 2).unflatten(1, (-1, 4)).unbind(2)
        low, *high = haar(*pixels)
        detail = torch.cat(high, 1)
        if self.mode == 'learned':
            detail = detail - self.predict(low)
            low = low + self.update(detail)
        return low, detail

    def synthesize(self, low, detail):
        if self.mode == 'learned':
            low = low - self.update(detail)
            detail = detail + self.predict(low)
        pixels = torch.stack(haar(low, *detail.chunk(3, 1)), dim=2).flatten(1, 2)
        return F.pixel_shuffle(pixels, 2)

    def reconstruct(self, deep, joint, skip, *, retention=None):
        low, detail = skip
        if retention is not None:
            detail = (detail.unflatten(1, (3, -1)) * retention.unsqueeze(2)).flatten(1, 2)
        if self.mode != 'fixed':
            detail = detail + self.detail_delta(joint)
        return self.synthesize(low + self.low_delta(deep), detail)


class LiftingCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        del self.HVE_block2, self.IE_block2, self.HVD_block2, self.ID_block2
        self.color_skip = LiftingSkip()
        self.light_skip = LiftingSkip()

    def down_to_quarter(self, hv, light):
        color = self.color_skip.analyze(hv)
        lum = self.light_skip.analyze(light)
        return self.color_skip.down(color[0]), self.light_skip.down(lum[0]), (color, lum)

    def up_to_half(self, hv, light, skip):
        joint = torch.cat((hv, light), 1)
        return (self.color_skip.reconstruct(hv, joint, skip[0]),
                self.light_skip.reconstruct(light, joint, skip[1]))


def options(parser):
    parser.add_argument('--bands', choices=('learned', 'haar-detail', 'fixed'), default='learned')


def configure(model, config):
    model.color_skip.mode = model.light_skip.mode = config['bands']


if __name__ == '__main__':
    run('av', LiftingCIDNet, options, configure, ('bands',))
