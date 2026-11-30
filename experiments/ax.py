"""AX: predict a whole-frame intensity residual field and reconstruct local detail."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.aa import ExposurePairs, sample_exposure, thumbnail
from experiments.af_backbone import AFBackbone, conv, run


class FieldPairs(ExposurePairs):
    def context_target(self, low, target):
        # Take the channel maximum before thumbnail resampling, as in HVI.
        return target.amax(0, keepdim=True) - low.amax(0, keepdim=True)


def remove_local_mean(detail):
    # Separable 17x17 box filter. Replicate padding preserves constants at image borders.
    smooth = F.avg_pool2d(F.pad(detail, (8, 8, 0, 0), mode='replicate'), (1, 17), 1)
    smooth = F.avg_pool2d(F.pad(smooth, (0, 0, 8, 8), mode='replicate'), (17, 1), 1)
    return detail - smooth


class ExposureFieldCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        self.field = nn.Sequential(conv(3, 64, 3), nn.SiLU(), nn.AvgPool2d(2),
                                   conv(64, 96, 3), nn.SiLU(), nn.AvgPool2d(2),
                                   conv(96, 96, 3), nn.SiLU(), conv(96, 1))
        self.quarter_light = conv(1, 72)
        self.half_light = conv(1, 36)
        self.intensity_mode = 'split'

    def enhance(self, hvi, stem, context):
        field, boxes = context
        hvi, hv, light, half_skip, full_skip = self.encode_stages(hvi, stem)
        light = light + self.quarter_light(sample_exposure(field, boxes, light.shape[-2:]))
        hv, light = self.up_to_half(hv, light, half_skip)
        light = light + self.half_light(sample_exposure(field, boxes, light.shape[-2:]))
        hv, light = self.up_to_full(hv, light, full_skip)
        field_crop = sample_exposure(field, boxes, hvi.shape[-2:])
        local = self.output_delta(hv, light)
        proposal = torch.cat((local[:, :2], field_crop + local[:, 2:]), 1)
        residual = self.refine_residual(hvi, proposal)
        local_light = residual[:, 2:] - field_crop
        if self.intensity_mode == 'split':
            local_light = remove_local_mean(local_light)
        result = hvi + torch.cat((residual[:, :2], field_crop + local_light), 1)
        return self.trans.PHVIT(result)

    def input_features(self, rgb):
        boxes = rgb.new_tensor([0, 0, 1, 1]).expand(len(rgb), -1)
        return (*super().input_features(rgb), (self.field(thumbnail(rgb)), boxes))

    def with_field(self, rgb, field, boxes):
        return self.enhance(*super().input_features(rgb), (field, boxes))


def backward(model, low, small, target_delta, boxes, target, objective, args):
    field = model.field(small)
    output = model.with_field(low, field, boxes)
    rec, perceptual = objective(model, output, target)
    target_field = F.adaptive_avg_pool2d(target_delta, field.shape[-2:])
    loss = rec + perceptual + args.field_weight * F.l1_loss(field, target_field)
    loss.backward()
    return loss.detach()


def options(parser):
    parser.add_argument('--intensity-mode', choices=('split', 'additive'), default='split')
    parser.add_argument('--context-mode', choices=('aligned', 'crop'), default='aligned')
    parser.add_argument('--field-weight', type=float, default=0.1)


def configure(model, config):
    if not math.isfinite(config['field_weight']) or config['field_weight'] < 0:
        raise ValueError('--field-weight must be finite and nonnegative')
    model.intensity_mode = config['intensity_mode']


if __name__ == '__main__':
    run('ax', ExposureFieldCIDNet, options, configure,
        ('intensity_mode', 'context_mode', 'field_weight'), backward=backward, dataset=FieldPairs)
