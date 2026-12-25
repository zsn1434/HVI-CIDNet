"""AY: an invertible, image-conditioned intensity coordinate for AF-wide."""
import math

import torch
from torch import nn

from experiments.aa import ContextCrops, thumbnail
from experiments.af_backbone import AFBackbone, conv, run
from net.HVI_transform import RGB_HVI


def luma(rgb):
    return 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


class AdaptiveCoordinateCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        self.beta_features = nn.Sequential(conv(3, 32, 3), nn.SiLU(), nn.AvgPool2d(2),
                                          conv(32, 48, 3), nn.SiLU(), nn.AdaptiveAvgPool2d(1))
        self.beta_out = nn.Conv2d(48, 1, 1)
        nn.init.zeros_(self.beta_out.weight)
        nn.init.constant_(self.beta_out.bias, -2.)
        self.beta_mode = 'image'
        # Use the same fixed HVI coordinates for supervision in every beta ablation.
        self.reference = RGB_HVI()
        del self.reference.density_k
        self.reference.register_buffer('density_k', torch.tensor([0.2]))

    def beta(self, small):
        if self.beta_mode == 'image':
            return self.beta_out(self.beta_features(small)).sigmoid()
        if self.beta_mode == 'shared':
            return self.beta_out.bias.sigmoid().view(1, 1, 1, 1)
        return small.new_tensor(float(self.beta_mode == 'luma'))

    def radius(self, intensity):
        return (torch.sin(intensity.clamp(0, 1) * (math.pi / 2)) + 1e-8).pow(self.trans.density_k)

    def encode_light(self, rgb, peak, beta):
        return torch.lerp(peak, luma(rgb), beta)

    def ray_scale(self, ray, beta):
        return 1 - beta + beta * luma(ray)

    def encode_color(self, rgb, beta):
        original = self.trans.HVIT(rgb)
        if self.beta_mode == 'max':
            return original
        peak = original[:, 2:]
        light = self.encode_light(rgb, peak, beta)
        color = original[:, :2] * (self.radius(light) / self.radius(peak))
        return torch.cat((color, light), 1)

    def decode_color(self, state, beta, *, inverse_saturation=None, apply_gates=True):
        """Disable evaluation-only gains when decoding intermediate observations."""
        if self.beta_mode == 'max' and apply_gates:
            return self.trans.PHVIT(state)
        light = state[:, 2:].clamp(0, 1)
        color = state[:, :2].clamp(-1, 1) / self.radius(light)
        ray = self.rgb_ray(color, inverse_saturation=inverse_saturation, apply_gates=apply_gates)
        scale = 1. if self.beta_mode == 'max' else self.ray_scale(ray, beta).clamp_min(1e-6)
        rgb = (light * ray / scale).clamp(0, 1)
        return rgb * self.trans.alpha if apply_gates and self.trans.gated2 else rgb

    def rgb_ray(self, color, *, inverse_saturation=None, apply_gates=True):
        color = color.clamp(-1, 1)
        x, y = color.split(1, 1)
        if color.dtype in (torch.float16, torch.bfloat16):
            x, y = x.float(), y.float()
        # atan2 backward can overflow before saturation cancels the near-gray singularity.
        near_gray = torch.maximum(x.abs(), y.abs()) < 1e-8
        x_safe = torch.where(near_gray, 1., x)
        y_safe = torch.where(near_gray, 0., y)
        hue6 = (torch.atan2(y_safe, x_safe) * (3 / math.pi)).remainder(6).to(color.dtype)
        saturation = torch.linalg.vector_norm(color, dim=1, keepdim=True)
        if inverse_saturation is not None:
            # Apply the evaluation gate in the original saturation coordinate.
            saturation = inverse_saturation(saturation)
        if apply_gates and self.trans.gated:
            saturation = saturation * self.trans.alpha_s
        phase = (hue6 + color.new_tensor([5, 3, 1])[None, :, None, None]).remainder(6)
        return 1 - saturation.clamp(max=1) * torch.minimum(phase, 4 - phase).clamp(0, 1)

    def restoration_state(self, hvi, hv, light, half_skip, full_skip):
        residual = self.refine_residual(hvi, self.proposal(hv, light, half_skip, full_skip))
        return hvi + residual

    def input_features(self, rgb, small=None):
        beta = self.beta(thumbnail(rgb) if small is None else small)
        hvi = self.encode_color(rgb, beta)
        stem = self.encode_intensity_input(rgb, hvi[:, 2:])
        return hvi, stem, beta

    def enhance(self, hvi, stem, beta):
        state = self.restoration_state(*self.encode_stages(hvi, stem))
        return self.decode_color(state, beta)

    def HVIT(self, rgb):
        return self.reference.HVIT(rgb)


def backward(model, low, small, target, objective, args):
    loss = sum(objective(model, model.enhance(*model.input_features(low, small)), target))
    loss.backward()
    return loss.detach()


def options(parser):
    parser.add_argument('--beta-mode', choices=('max', 'luma', 'shared', 'image'), default='image')


def configure(model, config):
    model.beta_mode = config['beta_mode']


if __name__ == '__main__':
    run('ay', AdaptiveCoordinateCIDNet, options, configure, ('beta_mode',),
        backward=backward, dataset=ContextCrops)
