"""I2 with a shared colour-conditioned lightness readout and polar HV refinement."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import resize
from experiments.bg_coarse_fine import expand_blocks, intensity_adapter
from experiments.bg_light_cues import CODE, PRIOR_CHANNELS, LightPrior, mean3
from experiments.bg_texture import remove_block_mean
from experiments.bg_unified import UnifiedCIDNet


class ColourCue(NamedTuple):
    features: torch.Tensor
    light: torch.Tensor
    chroma: torch.Tensor
    support: torch.Tensor


def length(x):
    return torch.linalg.vector_norm(x, dim=1, keepdim=True)


def unit_radius_hv(hv, radius):
    # Match both componentwise clamps in AY.decode_color and AY.rgb_ray.
    return (hv.clamp(-1., 1.) / radius.clamp_min(1.e-8)).clamp(-1., 1.)


def local_contrast(light):
    background = mean3(light)
    return (light - background) / (light + background).clamp_min(2 * CODE)


def hue_support(chroma, intensity):
    """Saturation-weighted circular agreement in an overlapping 3x3 neighbourhood."""
    saturation = length(chroma)
    agreement = length(mean3(chroma)) / mean3(saturation).clamp_min(CODE)
    return agreement.clamp_max(1.) * saturation / (saturation + .05) * intensity / (intensity + 2 * CODE)


def polar_update(hv, radius, source, adjustment):
    """Rotate the current colour and change saturation at the corrected intensity.

    Use the source direction when the current colour is undefined. If neither has
    a direction the output stays neutral. Avoid atan2 and its branch cut at red.
    """
    turn, delta_s = adjustment.tanh().chunk(2, 1)
    angle = math.pi * turn
    colour = unit_radius_hv(hv, radius)
    magnitude = length(colour)
    source_dir = F.normalize(source, dim=1, eps=1.e-6)
    direction = torch.where(magnitude > 1.e-8, colour / magnitude.clamp_min(1.e-8), source_dir)
    h, v = direction.chunk(2, 1)
    rotated = angle.cos() * direction + angle.sin() * torch.cat((-v, h), 1)
    saturation = (magnitude.clamp_max(1.) + delta_s).clamp(0., 1.)
    return rotated * saturation * radius


class HueJointCIDNet(UnifiedCIDNet):
    def __init__(self):
        super().__init__('i2_additive')
        self.group = 'hue_joint'
        self.hue_sum, self.hue_count = 0., 0
        self.prior = LightPrior('hue')
        width = self.IE_block0[1].out_channels
        self.fusion = nn.Sequential(nn.Conv2d(width + PRIOR_CHANNELS + 1, 32, 1),
                                    nn.SiLU(), nn.Conv2d(32, width, 1))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)
        # Current draft + three source cues, two lightness differences and colour features.
        self.coarse_guide = intensity_adapter(6 + 2 + PRIOR_CHANNELS)
        # Coarse HVI, saturation, cosine/sine of the angle difference, support, colour features.
        self.fine[0] = nn.Conv2d(7 + PRIOR_CHANNELS, self.fine[0].out_channels, 1)

    def lightness(self, rgb, features):
        # Same bounded readout as LightPrior.auxiliary_loss, including the gray axis.
        return torch.lerp(rgb.amin(1, keepdim=True), rgb.amax(1, keepdim=True),
                          self.prior.readout(features).sigmoid())

    def input_features(self, rgb):
        hvi, stem, _ = super().input_features(rgb)
        intensity = hvi[:, 2:]
        chroma = hvi[:, :2] / self.radius(intensity).clamp_min(1.e-8)
        support = hue_support(chroma, intensity)
        features = self.prior(rgb)
        cue = ColourCue(features, self.lightness(rgb, features), chroma, support)
        return hvi, stem + self.fusion(torch.cat((stem, features, support), 1)), cue

    def relight(self, cue, intensity):
        """Keep measured hue and saturation, changing only the I2 coordinate."""
        intensity = intensity.clamp(0., 1.)
        return torch.cat((cue.chroma * self.radius(intensity), intensity), 1)

    @torch.no_grad()
    def comparison_pair(self, draft, cue):
        """Match I2 before reading colour, lowering both previews if either would clip."""
        intensity = draft[:, 2:].clamp(0., 1.)
        radius = self.radius(intensity)
        ref = self.relight(cue, intensity)

        def ray(state):
            colour = unit_radius_hv(state[:, :2], radius)
            return self.rgb_ray(colour, apply_gates=False)

        low_ray, draft_ray = ray(ref), ray(draft)
        # Each ray has peak 1, so I2(ray) is the largest feasible intensity.
        low_max, draft_max = self.intensity(low_ray), self.intensity(draft_ray)
        common = torch.minimum(intensity, torch.minimum(low_max, draft_max))
        return low_ray * (common / low_max), draft_ray * (common / draft_max)

    def compare_light(self, draft, cue):
        # Stop at the provisional RGB inverse. The paired readout is trainable.
        rgb_ref, rgb_draft = self.comparison_pair(draft, cue)
        ref_light = self.lightness(rgb_ref, self.prior(rgb_ref))
        draft_light = self.lightness(rgb_draft, self.prior(rgb_draft))
        difference = ref_light - draft_light
        contrast = local_contrast(ref_light) - local_contrast(draft_light)
        return torch.cat((difference, contrast), 1) * cue.support

    def coarse_state(self, hvi, draft, cue):
        # Keep the original exposure scale even when the draft predicts black.
        inputs = torch.cat((draft, hvi[:, 2:], cue.light, cue.support), 1)
        pooled = F.avg_pool2d(inputs, 2)
        change = self.compare_light(draft, cue)
        guide = torch.cat((pooled, F.avg_pool2d(change, 2), F.avg_pool2d(cue.features, 2)), 1)
        delta_hv, delta_i = self.coarse(pooled).split((2, 1), 1)
        delta_i = delta_i + self.coarse_guide(guide)
        size = draft.shape[-2:]
        light = draft[:, 2:] + expand_blocks(delta_i) + remove_block_mean(resize(delta_i, size))
        return torch.cat((draft[:, :2] + resize(delta_hv, size), light), 1)

    def fine_state(self, coarse, cue):
        hv, intensity = coarse.split((2, 1), 1)
        radius = self.radius(intensity)
        # Signed cross product exposes which way to turn. A negative dot product
        # remains a cue, not a command to copy or reject the measured colour.
        with torch.no_grad():
            colour = unit_radius_hv(hv, radius)
            h, v = F.normalize(colour, dim=1, eps=1.e-6).chunk(2, 1)
            u, w = F.normalize(cue.chroma, dim=1, eps=1.e-6).chunk(2, 1)
            agreement = torch.cat((h * u + v * w, h * w - v * u), 1) * cue.support
            saturation = length(colour).clamp_max(1.)
        features = torch.cat((coarse, saturation, agreement, cue.support, cue.features), 1)
        correction = self.fine(features)
        corrected = polar_update(hv, radius, cue.chroma, correction)
        return torch.cat((corrected, intensity), 1)

    def enhance(self, hvi, stem, cue):
        _, *stages = self.encode_stages(hvi, stem)
        draft = hvi + self.proposal(*stages)
        coarse = self.coarse_state(hvi, draft, cue)
        return self.decode_color(self.fine_state(coarse, cue), None)
