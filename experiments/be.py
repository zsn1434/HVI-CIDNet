"""AY with coordinate-aware downsampling and explicit I/HV exchange."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay
from experiments.aa import ContextCrops
from experiments.af_backbone import conv, resize, run
from net.transformer_utils import NormDownsample


def intensity(rgb, beta):
    return torch.lerp(rgb.amax(1, keepdim=True), ay.luma(rgb), beta)


def scale_context(rgb, mean_light, beta):
    """Return pooled RGB, its intensity, and the local and accumulated pooling gaps."""
    pooled = F.avg_pool2d(rgb, 2)
    level = intensity(pooled, beta)
    mean_light = F.avg_pool2d(mean_light, 2)
    local_gap = (F.avg_pool2d(intensity(rgb, beta), 2) - level).clamp_min(0)
    total_gap = (mean_light - level).clamp_min(0)
    return pooled, mean_light, torch.cat((level, local_gap, total_gap), 1)


def color_update(rgb, candidate, beta):
    light_delta = intensity(rgb + candidate, beta) - intensity(rgb, beta)
    return candidate - light_delta, light_delta


def fit_rgb(rgb, beta):
    """Fit to the RGB cube by moving toward gray at the requested intensity."""
    level = intensity(rgb, beta)
    target = level.clamp(0, 1)
    color = rgb - level
    upper = color.amax(1, keepdim=True).clamp_min(1e-6)
    lower = (-color.amin(1, keepdim=True)).clamp_min(1e-6)
    keep = torch.minimum((1 - target) / upper, target / lower).clamp(max=1)
    fits = (rgb.amin(1, keepdim=True) >= 0) & (rgb.amax(1, keepdim=True) <= 1)
    return torch.where(fits, rgb, (target + keep * color).clamp(0, 1))


class CoordinateDownsample(NormDownsample):
    def __init__(self, width, out_width, guide_channels):
        super().__init__(width, out_width)
        self.guide = nn.Sequential(conv(guide_channels, 24, 3), nn.SiLU(), conv(24, out_width))
        nn.init.zeros_(self.guide[-1].weight)

    def forward(self, features, guide=None):
        if guide is None:
            return super().forward(features)
        return self.prelu(self.down[0](F.avg_pool2d(features, 2)) + self.guide(guide))


class CoordinateExchange(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.color = nn.Sequential(conv(width + 9, width, 3), nn.SiLU(), conv(width, 3))
        self.exposure = nn.Sequential(conv(width + 6, width, 3), nn.SiLU(), conv(width, 2))
        self.learned_delta = conv(3, 1)
        nn.init.constant_(self.learned_delta.weight, 1 / 3)
        self.color_feedback = conv(6, width, 3)
        self.light_feedback = conv(3, width, 3)

    def forward(self, hv, light, rgb, observed, cues, beta, mode):
        level = cues[:, :1]
        current = intensity(rgb, beta)
        candidate = 0.125 * self.color(torch.cat((hv, rgb, observed, cues), 1)).tanh()
        if mode == 'analytic':
            chroma, suggested = color_update(rgb, candidate, beta)
        else:
            suggested = self.learned_delta(candidate)
            chroma = candidate - suggested

        evidence = torch.cat((light, cues, current, current - level, suggested), 1)
        exposure, gate = self.exposure(evidence).chunk(2, 1)
        requested = 0.125 * exposure.tanh() + gate.sigmoid() * suggested
        updated = fit_rgb(rgb + chroma + requested, beta)
        output_light = intensity(updated, beta)
        hv = hv + 0.2 * self.color_feedback(torch.cat((chroma, updated - rgb), 1))
        light = light + 0.2 * self.light_feedback(torch.cat((output_light - current, suggested, output_light), 1))
        return hv, light, updated


class CoordinateBackboneCIDNet(ay.AdaptiveCoordinateCIDNet):
    def __init__(self):
        super().__init__()
        self.HVE_block1 = CoordinateDownsample(36, 36, 18)
        self.HVE_block2 = CoordinateDownsample(36, 72, 18)
        self.IE_block1 = CoordinateDownsample(36, 36, 3)
        self.IE_block2 = CoordinateDownsample(36, 72, 3)
        self.quarter_exchange = CoordinateExchange(72)
        self.half_exchange = CoordinateExchange(36)
        self.downsample_mode = 'coordinate'
        self.exchange_mode = 'analytic'
        self.gap_feedback = True

    def input_features(self, rgb, small=None):
        return (*super().input_features(rgb, small), rgb)

    def downsample(self, hv, light, rgb, pooled, cues, hv_block, light_block):
        if self.downsample_mode == 'legacy':
            return hv_block(hv), light_block(light)
        phase_rgb = F.pixel_unshuffle(rgb, 2) - pooled.repeat_interleave(4, dim=1)
        hv_guide = torch.cat((pooled, phase_rgb, cues), 1)
        return hv_block(hv, hv_guide), light_block(light, cues)

    def exchange_cues(self, cues):
        if self.downsample_mode == 'coordinate' and self.gap_feedback:
            return cues
        return torch.cat((cues[:, :1], torch.zeros_like(cues[:, 1:])), 1)

    def enhance(self, hvi, stem, beta, rgb):
        if self.downsample_mode == self.exchange_mode == 'legacy':
            return super().enhance(hvi, stem, beta)

        rgb_half, mean_half, cues_half = scale_context(rgb, hvi[:, 2:], beta)
        rgb_quarter, _, cues_quarter = scale_context(rgb_half, mean_half, beta)
        hv_full = self.HVE_block0(hvi)
        hv, light = self.downsample(hv_full, stem, rgb, rgb_half, cues_half, self.HVE_block1, self.IE_block1)
        half_skip = self.HV_LCA1(hv, light), self.I_LCA1(light, hv)
        hv, light = self.downsample(*half_skip, rgb_half, rgb_quarter, cues_quarter, self.HVE_block2, self.IE_block2)
        hv, light, hv_skip, light_skip = self.quarter_encoder(hv, light, hvi)
        hv, light = self.bottleneck(self.HVE_block3(hv), self.IE_block3(light))
        hv = self.HVD_block3(hv, hv_skip)
        light = self.ID_block3(light, light_skip)

        full_skip = hv_full, stem
        if self.exchange_mode == 'legacy':
            hv, light = self.quarter_decoder(hv, light, hvi)
            proposal = self.proposal(hv, light, half_skip, full_skip)
        else:
            hv, light, updated = self.quarter_exchange(
                hv, light, rgb_quarter, rgb_quarter, self.exchange_cues(cues_quarter), beta, self.exchange_mode)
            hv, light = self.up_to_half(hv, light, half_skip)
            # Carry the quarter-scale correction while retaining half-scale observations.
            current = fit_rgb(rgb_half + resize(updated - rgb_quarter, rgb_half.shape[-2:]), beta)
            hv, light, _ = self.half_exchange(
                hv, light, current, rgb_half, self.exchange_cues(cues_half), beta, self.exchange_mode)
            hv = self.HVD_block1(hv, hv_full)
            light = self.ID_block1(light, stem)
            proposal = self.output_delta(hv, light)

        return self.decode_color(hvi + self.refine_residual(hvi, proposal), beta)


def options(parser):
    ay.options(parser)
    parser.add_argument('--downsample', choices=('coordinate', 'legacy'), default='coordinate')
    parser.add_argument('--exchange', choices=('analytic', 'learned', 'legacy'), default='analytic')
    parser.add_argument('--no-gap-feedback', action='store_true')


def configure(model, config):
    ay.configure(model, config)
    model.downsample_mode = config['downsample']
    model.exchange_mode = config['exchange']
    model.gap_feedback = not config['no_gap_feedback']


if __name__ == '__main__':
    run('be', CoordinateBackboneCIDNet, options, configure,
        ('beta_mode', 'downsample', 'exchange', 'no_gap_feedback'), backward=ay.backward, dataset=ContextCrops)
