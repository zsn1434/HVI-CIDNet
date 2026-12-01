"""AY coordinates with guided lifting skips and an intensity-preserving decoder."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay
from experiments.aa import ContextCrops
from experiments.af_backbone import conv, resize, run
from experiments.av import LiftingSkip
from experiments.g import haar


def compose_rgb(light, ray, beta, *, preserve_light):
    """For a unit RGB ray, enforce its gamut bound while retaining AY intensity."""
    light = light.clamp(0, 1)
    ray_level = 1 - beta + beta * ay.luma(ray)
    if preserve_light:
        # Moving the ray toward white raises its level while preserving HSV hue.
        exceeds_gamut = light > ray_level
        slack = torch.where(exceeds_gamut, 1 - ray_level, 1.)
        keep = (1 - light) / slack
        ray = torch.where(exceeds_gamut, 1 - keep * (1 - ray), ray)
        ray_level = 1 - beta + beta * ay.luma(ray)
    return (light * ray / ray_level.clamp_min(1e-6)).clamp(0, 1)


def directional_energy(detail):
    return detail.unflatten(1, (3, -1)).abs().mean(2)


def intensity_cues(guide):
    half = F.avg_pool2d(guide, 2)
    pixels = F.pixel_unshuffle(half, 2).unbind(1)
    mean, *high = haar(*pixels)
    return torch.stack((mean * 0.5, *[band.abs() for band in high]), 1)


def chroma_context(width):
    layers = nn.Sequential(conv(10, width, 3), nn.SiLU(), conv(width, 2))
    nn.init.zeros_(layers[-1].weight)
    return layers


class CoordinateDecoderCIDNet(ay.AdaptiveCoordinateCIDNet):
    def __init__(self):
        super().__init__()
        self.coarse_chroma = chroma_context(32)
        self.fine_chroma = chroma_context(16)
        self.decoder_mode = 'preserve'

    def restore_half(self, hv, light, skip):
        hv, light = self.up_to_half(hv, light, skip)
        return hv, light, None

    @staticmethod
    def correct_chroma(context, color, light, light_delta, retention):
        if retention is None:
            retention = torch.ones_like(light).expand(-1, 6, -1, -1)
        return context(torch.cat((color, light, light_delta, retention), 1))

    def separated_state(self, hvi, hv, light, half_skip, full_skip):
        hv, light, retention = self.restore_half(hv, light, half_skip)
        hv, light = self.up_to_full(hv, light, full_skip)
        source_light = hvi[:, 2:]
        # Undo the radius at the source only. Predict all subsequent chroma in this plane.
        source_color = (hvi[:, :2] / self.radius(source_light)).clamp(-1, 1)
        guide = torch.cat((source_color, source_light), 1)
        proposal = self.output_delta(hv, light)
        coarse_input = F.avg_pool2d(torch.cat((guide, proposal), 1), 2)
        color_delta, light_delta = self.coarse(coarse_input).split((2, 1), 1)
        half_guide, half_proposal = coarse_input.chunk(2, 1)
        half_state = half_guide + half_proposal
        half_light = (half_state[:, 2:] + light_delta).clamp(0, 1)
        half_retention = None if retention is None else resize(retention, half_light.shape[-2:])
        color_delta = color_delta + self.correct_chroma(
            self.coarse_chroma, half_state[:, :2] + color_delta, half_light, light_delta, half_retention)
        coarse = guide + proposal + resize(torch.cat((color_delta, light_delta), 1), guide.shape[-2:])

        color_delta, light_delta = self.fine(torch.cat((guide, coarse - guide), 1)).split((2, 1), 1)
        out_light = (coarse[:, 2:] + light_delta).clamp(0, 1)
        full_retention = None if retention is None else resize(retention, out_light.shape[-2:])
        out_color = coarse[:, :2] + color_delta
        out_color = out_color + self.correct_chroma(
            self.fine_chroma, out_color, out_light, light_delta, full_retention)
        return out_light, out_color

    def render(self, hvi, stem, beta, *, skip_guide=None):
        stages = self.encode_stages(hvi, stem, skip_guide=skip_guide)
        if self.decoder_mode == 'hvi':
            return self.decode_color(self.restoration_state(*stages), beta)
        light, color = self.separated_state(*stages)
        rgb = compose_rgb(light, self.rgb_ray(color), beta, preserve_light=self.decoder_mode == 'preserve')
        return rgb * self.trans.alpha if self.trans.gated2 else rgb

    def enhance(self, hvi, stem, beta):
        return self.render(hvi, stem, beta)


class GuidedCoordinateCIDNet(CoordinateDecoderCIDNet):
    def __init__(self):
        super().__init__()
        del self.HVE_block2, self.IE_block2, self.HVD_block2, self.ID_block2
        self.color_skip = LiftingSkip()
        self.light_skip = LiftingSkip()
        self.deep_guide = conv(144, 16)
        self.band_gate = nn.Sequential(conv(26, 32, 3), nn.SiLU(), nn.Conv2d(32, 6, 1))
        nn.init.zeros_(self.band_gate[-1].weight)
        nn.init.constant_(self.band_gate[-1].bias, math.log(9))
        self.skip_mode = 'guided'

    def input_features(self, rgb, small=None):
        hvi, stem, beta = super().input_features(rgb, small)
        guide = rgb.amax(1, keepdim=True) if self.skip_mode == 'max' else hvi[:, 2:]
        return hvi, stem, beta, guide

    def enhance(self, hvi, stem, beta, guide):
        return self.render(hvi, stem, beta, skip_guide=guide)

    def half_to_quarter(self, hv, light, guide):
        color = self.color_skip.analyze(hv)
        intensity = self.light_skip.analyze(light)
        cues = None if self.skip_mode == 'av' else intensity_cues(guide)
        return self.color_skip.down(color[0]), self.light_skip.down(intensity[0]), (color, intensity, cues)

    def restore_half(self, hv, light, skip):
        color, intensity, cues = skip
        joint = torch.cat((hv, light), 1)
        retention = None
        color_weight = light_weight = None
        if cues is not None:
            features = torch.cat((cues, directional_energy(color[1]), directional_energy(intensity[1]),
                                  self.deep_guide(joint)), 1)
            retention = self.band_gate(features).sigmoid()
            color_weight, light_weight = retention.chunk(2, 1)
        hv = self.color_skip.reconstruct(hv, joint, color, retention=color_weight)
        light = self.light_skip.reconstruct(light, joint, intensity, retention=light_weight)
        return hv, light, retention

    def up_to_half(self, hv, light, skip):
        hv, light, _ = self.restore_half(hv, light, skip)
        return hv, light


def decoder_options(parser):
    ay.options(parser)
    parser.add_argument('--decoder', choices=('hvi', 'clip', 'preserve'), default='preserve')


def decoder_configure(model, config):
    ay.configure(model, config)
    model.decoder_mode = config['decoder']


def options(parser):
    decoder_options(parser)
    parser.add_argument('--skip-mode', choices=('guided', 'max', 'av'), default='guided')


def configure(model, config):
    decoder_configure(model, config)
    model.skip_mode = config['skip_mode']


if __name__ == '__main__':
    run('bc', GuidedCoordinateCIDNet, options, configure, ('beta_mode', 'decoder', 'skip_mode'),
        backward=ay.backward, dataset=ContextCrops)
