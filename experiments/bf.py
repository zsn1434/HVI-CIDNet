"""Exposure-aligned orthogonal coordinates for color detail in a multiscale skip."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, coordinate_pyramid
from experiments.af_backbone import conv, run


def reflector(rgb, beta, adaptive=True):
    # Smooth max supplies a stable local direction even at ties. Reflect n onto -e_R.
    weights = rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    if adaptive:
        normal = torch.lerp((rgb / 0.04).softmax(1), weights, beta)
    else:
        normal = weights
    axis = rgb.new_tensor([1., 0., 0.]).view(1, 3, 1, 1)
    return F.normalize(F.normalize(normal, dim=1) + axis, dim=1).unsqueeze(2)


def reflect(patches, vector):
    # patches: B x RGB x four spatial phases x H x W
    return patches - 2 * vector * (patches * vector).sum(1, keepdim=True)


class FrameSkipCIDNet(coordinate_pyramid.CoordinatePyramid):
    def __init__(self):
        super().__init__()
        self.frame_mode = 'adaptive'
        self.move_frame = True
        self.down_light = nn.Sequential(conv(36 * 4 + 4, 80), nn.SiLU(), conv(80, 72, 3))
        self.down_color = nn.Sequential(conv(36 * 4 + 8, 80), nn.SiLU(), conv(80, 72, 3))
        self.preview = conv(144, 3, 3)
        self.decode_detail = nn.Sequential(conv(144 + 12, 64), nn.SiLU(), conv(64, 64, 3),
                                           nn.SiLU(), conv(64, 12))
        self.lift_color = conv(36 + 3, 36, 3)
        self.lift_light = conv(36 + 1, 36, 3)
        nn.init.zeros_(self.decode_detail[-1].weight)

    def half_to_quarter(self, hv, light, guide):
        rgb, beta = guide
        patches = F.pixel_unshuffle(F.avg_pool2d(rgb, 2), 2).unflatten(1, (3, 4))
        center = patches.mean(2)
        source = reflector(center, beta, self.frame_mode == 'adaptive')
        detail = reflect(patches - center.unsqueeze(2), source)
        if self.encoder_enabled:
            color_input = torch.cat((F.pixel_unshuffle(hv, 2), detail[:, 1:].flatten(1, 2)), 1)
            light_input = torch.cat((F.pixel_unshuffle(light, 2), detail[:, 0]), 1)
            deep_hv, deep_light = self.down_color(color_input), self.down_light(light_input)
        else:
            deep_hv, deep_light, _ = self.down_to_quarter(hv, light)
        return deep_hv, deep_light, (hv, light, center, beta, source, detail)

    def up_to_half(self, hv, light, skip):
        hv_skip, light_skip, center, beta, source, detail = skip
        if not self.decoder_enabled:
            return super().up_to_half(hv, light, (hv_skip, light_skip))
        joint = torch.cat((hv, light), 1)
        target = source
        if self.move_frame:
            preview = (center + 0.25 * self.preview(joint).tanh()).clamp(0, 1)
            target = reflector(preview, beta, self.frame_mode == 'adaptive')
        transported = reflect(reflect(detail, source), target)
        delta = self.decode_detail(torch.cat((joint, transported.flatten(1, 2)), 1)).unflatten(1, (3, 4))
        # Each update changes detail only, preserving the four-phase mean.
        coeff = transported + delta - delta.mean(2, keepdim=True)
        rgb_detail = F.pixel_shuffle(reflect(coeff, target).flatten(1, 2), 2)
        signed_light = F.pixel_shuffle(-coeff[:, 0], 2)
        hv_skip = hv_skip + self.lift_color(torch.cat((hv_skip, rgb_detail), 1))
        light_skip = light_skip + self.lift_light(torch.cat((light_skip, signed_light), 1))
        return super().up_to_half(hv, light, (hv_skip, light_skip))


def options(parser):
    coordinate_pyramid.options(parser)
    parser.add_argument('--frame', choices=('adaptive', 'fixed'), default='adaptive')
    parser.add_argument('--freeze-frame', action='store_true')


def configure(model, config):
    coordinate_pyramid.configure(model, config)
    model.frame_mode = config['frame']
    model.move_frame = not config['freeze_frame']


if __name__ == '__main__':
    run('bf', FrameSkipCIDNet, options, configure, (*coordinate_pyramid.CONFIG_KEYS, 'frame', 'freeze_frame'),
        backward=ay.backward, dataset=ay.ContextCrops)
