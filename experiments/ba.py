"""BA: feed low-light reprojection error into the quarter-scale decoder."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.aa import ContextCrops, thumbnail
from experiments.af_backbone import AFBackbone, conv, run
from experiments.ay import luma
from experiments.ba_curve import ExposureCurve, read_curve


class ReprojectionCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        self.curve = ExposureCurve().requires_grad_(False)
        self.candidate = conv(144, 3)
        self.feedback = nn.Sequential(conv(9, 64, 3), nn.SiLU(), conv(64, 64, 3),
                                      nn.SiLU(), conv(64, 144))
        nn.init.zeros_(self.feedback[-1].weight)
        self.feedback_mode = 'reproject'

    def input_features(self, rgb, small=None):
        hvi, stem = super().input_features(rgb)
        return hvi, stem, rgb, thumbnail(rgb) if small is None else small

    def enhance(self, hvi, stem, rgb, small):
        hvi, hv, light, half_skip, full_skip = self.encode_stages(hvi, stem)
        delta = self.candidate(torch.cat((hv, light), 1))
        if self.feedback_mode == 'local':
            cues = torch.cat((delta, hv[:, :3], light[:, :3]), 1)
        else:
            state = F.avg_pool2d(hvi, 4) + delta
            normal = self.trans.PHVIT(state, gated=False, gated2=False)
            low = F.avg_pool2d(rgb, 4)
            observed, candidate = luma(low), luma(normal)
            projected = candidate
            error = torch.zeros_like(observed)
            if self.feedback_mode == 'reproject':
                projected = self.curve(candidate, self.curve.knots(small))
                error = observed - projected
            cues = torch.cat((low, normal, observed, projected, error), 1)
        color_update, light_update = self.feedback(cues).chunk(2, 1)
        return self.decode(hvi, hv + color_update, light + light_update, half_skip, full_skip)


def backward(model, low, small, target, objective, args):
    loss = sum(objective(model, model.enhance(*model.input_features(low, small)), target))
    loss.backward()
    return loss.detach()


def options(parser):
    parser.add_argument('--curve-checkpoint', type=Path)
    parser.add_argument('--feedback-mode', choices=('reproject', 'state', 'local'), default='reproject')


def configure(model, config):
    model.feedback_mode = config['feedback_mode']


def prepare_train(model, args):
    if model.feedback_mode == 'reproject':
        if not args.curve_checkpoint:
            raise ValueError('First fit experiments.ba_curve and supply --curve-checkpoint')
        read_curve(args.curve_checkpoint, model.curve)


if __name__ == '__main__':
    run('ba', ReprojectionCIDNet, options, configure, ('feedback_mode',),
        backward=backward, dataset=ContextCrops, prepare_train=prepare_train)
