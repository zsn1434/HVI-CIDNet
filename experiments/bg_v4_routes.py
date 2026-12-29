"""Four full-training V4 variants. Only HV attention and/or pre-fine chroma change."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments import runner
from experiments.bg_dual_structure import local_mean
from experiments.bg_v4_common import V4Extension, add_options, setup_run

VARIANT = 'bg_v4_routes'
GROUPS = ('hv', 'color', 'color_hv', 'frequency')


def diagonal_means(x):
    """Two complementary views on the same 2x2 grid, even for a 50x75 feature map."""
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
    return ((x[..., ::2, ::2] + x[..., 1::2, 1::2]) * .5,
            (x[..., ::2, 1::2] + x[..., 1::2, ::2]) * .5)


class HVAttention(nn.Module):
    """Keep CAB's projections and V. Add a bounded correction to its channel attention."""

    def __init__(self, cab, route):
        super().__init__()
        if route not in ('hv', 'frequency'):
            raise ValueError(f'Unknown attention route: {route}')
        self.route = route
        # Preserve the original keys and initialization, including the temperature.
        self.num_heads = cab.num_heads
        self.temperature = cab.temperature
        self.q, self.q_dwconv = cab.q, cab.q_dwconv
        self.kv, self.kv_dwconv = cab.kv, cab.kv_dwconv
        self.project_out = cab.project_out
        self.mix = nn.Parameter(torch.zeros(1, self.project_out.out_channels, 1, 1))

    def heads(self, x):
        b, c = x.shape[:2]
        return x.reshape(b, self.num_heads, c // self.num_heads, -1)

    def similarity(self, q, k):
        # Detail maps can vanish on flat areas, including under autocast.
        eps = 1.e-6 if q.dtype in (torch.float16, torch.bfloat16) else 1.e-12
        q = F.normalize(self.heads(q), dim=-1, eps=eps)
        k = F.normalize(self.heads(k), dim=-1, eps=eps)
        return q @ k.transpose(-2, -1)

    def alternate(self, q, k):
        if self.route == 'frequency':
            return self.similarity(q - local_mean(q, 5), k - local_mean(k, 5))
        qa, qb = diagonal_means(q)
        ka, kb = diagonal_means(k)
        return .5 * (self.similarity(qa, kb) + self.similarity(qb, ka))

    def forward(self, hv, light):
        q = self.q_dwconv(self.q(hv))
        k, v = self.kv_dwconv(self.kv(light)).chunk(2, 1)
        values = self.heads(v)

        def read(sim):
            weights = (sim * self.temperature).softmax(dim=-1)
            return self.project_out((weights @ values).reshape_as(hv))

        base = read(self.similarity(q, k))
        delta = read(self.alternate(q, k)) - base
        # Match the pilot's per-image RMS. Only the rescaling statistic is
        # detached. Both attention paths and all V4 weights train together.
        with torch.no_grad():
            def rms(x):
                return x.float().square().mean((1, 2, 3), keepdim=True).sqrt()
            scale = (rms(base) / (rms(delta) + 1.e-8)).clamp_max(30.)
        return base + .35 * self.mix.tanh() * (delta * scale.to(delta.dtype))


def unit_hv(rgb):
    """HSV saturation times circular hue, before the HVI brightness contraction."""
    r, g, b = rgb.chunk(3, dim=1)
    peak = rgb.amax(1, keepdim=True)
    span = peak - rgb.amin(1, keepdim=True)
    d = span.clamp_min(1.e-6)
    sector = torch.where(peak == r, (g - b) / d,
                         torch.where(peak == g, 2. + (b - r) / d, 4. + (r - g) / d))
    angle = sector * (math.pi / 3)
    polar = torch.cat((angle.cos(), angle.sin()), 1) * span
    # Hue is undefined on the gray axis. A linear opponent basis there
    # keeps a usable color gradient at exact gray, including at zero gain.
    neutral = torch.cat((r - .5 * (g + b), (math.sqrt(3) / 2) * (g - b)), 1)
    return torch.where(span > 1.e-6, polar, neutral) / peak.clamp_min(1. / 255.)


class SceneColor(nn.Module):
    """Estimate one color direction per image, with a continuous exposure-dependent strength."""

    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 3))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    @staticmethod
    def statistics(low_i2, coarse_rgb):
        """Return four opponent-color vectors and a unit-mean spatial gain map."""
        rgb = local_mean(coarse_rgb.float(), 5)
        dark = 1. / (1. + 25.5 * local_mean(low_i2.float(), 5))
        peak = rgb.amax(1, keepdim=True)
        sat = (peak - rgb.amin(1, keepdim=True)) / (peak + 1. / 255.)
        neutral = torch.exp(-.5 * (sat / .15).square())
        neutral = neutral * ((255 * peak - 4) / 8).clamp(0, 1) * ((250 - 255 * peak) / 15).clamp(0, 1)
        # Use the global color if there is less than one effective pixel.
        weights = torch.cat((torch.ones_like(dark), neutral, dark, 1. - dark), 1).flatten(2)
        mass = weights.sum(-1, keepdim=True)
        means = torch.bmm(weights, rgb.flatten(2).transpose(1, 2)) / mass.clamp_min(1.)
        means = torch.where(mass >= 1., means, means[:, :1])
        log_rgb = torch.log1p(255 * means)
        cues = log_rgb - log_rgb.mean(-1, keepdim=True)
        strength = 1. + dark
        return cues.flatten(1), strength / strength.mean((-2, -1), keepdim=True)

    def forward(self, low_i2, coarse_rgb):
        with torch.autocast(device_type=coarse_rgb.device.type, enabled=False):
            rgb = coarse_rgb.float()
            cues, strength = self.statistics(low_i2, rgb)
            raw = self.predict(cues.to(self.predict[0].weight.dtype)).float().tanh()
            direction = raw - raw.mean(1, keepdim=True)
            direction = .05 * direction / direction.abs().amax(1, keepdim=True).clamp_min(1.)
            adjusted = rgb * torch.exp(direction[:, :, None, None] * strength)
            # Apply the *change* in color only. A zero gain leaves the latent
            # state intact even if decoding a draft would clip some RGB values.
            return unit_hv(adjusted) - unit_hv(rgb)


class RoutesCIDNet(V4Extension):
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        self.scene = SceneColor() if group in ('color', 'color_hv') else None
        if group in ('hv', 'color_hv', 'frequency'):
            route = 'frequency' if group == 'frequency' else 'hv'
            for i in range(1, 7):
                block = getattr(self, f'HV_LCA{i}')
                block.ffn = HVAttention(block.ffn, route)

    def correct(self, hvi, proposal):
        if self.scene is None:
            return super().correct(hvi, proposal)
        coarse = self.coarse_state(hvi + proposal)
        rgb = self.decode_color(coarse, None, apply_gates=False)
        delta = self.scene(hvi[:, 2:], rgb)
        ic = coarse[:, 2:]
        hvc = coarse[:, :2] + self.radius(ic) * delta.to(coarse.dtype)
        calibrated = torch.cat((hvc, ic), 1)
        detail = self.fine(torch.cat((torch.zeros_like(calibrated), calibrated), 1))
        return torch.cat((hvc + detail, ic), 1)


def options(parser):
    add_options(parser, GROUPS)


if __name__ == '__main__':
    runner.main(VARIANT, RoutesCIDNet, runner.standard_backward, options,
                model_keys=('group',), setup_run=setup_run)
