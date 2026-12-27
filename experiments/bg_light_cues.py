"""Low-image descriptors and training-only perceptual lightness targets."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.bg_light_fixed import adapt_maps, gray_map, linear_luminance

PRIOR_CHANNELS = 8
INPUT_CHANNELS = {'hue': 4, 'gray': 1, 'adapt': 3, 'boundary': 9}
CODE = 1. / 255.


def hue_channels(rgb):
    """Colour above the achromatic floor, plus saturation. Neutral pixels map to zero."""
    floor = rgb.amin(1, keepdim=True)
    peak = rgb.amax(1, keepdim=True)
    span = peak - floor
    return torch.cat(((rgb - floor) / span.clamp_min(CODE), span / peak.clamp_min(CODE)), 1)


def differences(x):
    """Signed right-minus-centre, then down-minus-centre. No wrap at the frame."""
    dx = x[..., 1:] - x[..., :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return torch.cat((F.pad(dx, (0, 1)), F.pad(dy, (0, 0, 0, 1))), 1)


def boundary_channels(rgb):
    peak = rgb.amax(1, keepdim=True)
    chromaticity = rgb / rgb.sum(1, keepdim=True).clamp_min(CODE)
    return torch.cat((peak, differences(peak), differences(chromaticity)), 1)


def lab_lightness(rgb):
    """CIE L* of sRGB, scaled to [0, 1]. Only used to construct training labels."""
    y = linear_luminance(rgb)
    threshold = (6. / 29.) ** 3
    return torch.where(y > threshold, 1.16 * y.clamp_min(threshold).pow(1. / 3.) - .16,
                       (24389. / 2700.) * y)


def contrast_pairs(field, step, floor):
    """Horizontal and vertical relative contrast, excluding missing neighbours."""
    right = field[..., step:]
    left = field[..., :-step]
    down = field[..., step:, :]
    up = field[..., :-step, :]
    return ((right - left) / (left + right).clamp_min(floor),
            (down - up) / (up + down).clamp_min(floor))


def mean3(field):
    return F.avg_pool2d(field, 3, 1, 1, count_include_pad=False)


class LightPrior(nn.Module):
    """P is shared by the injection and, for hue/boundary, a train-only readout."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        k = 1 if kind == 'hue' else 3
        self.encoder = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS[kind], 16, k, padding=k // 2, padding_mode='replicate'),
            nn.SiLU(),
            nn.Conv2d(16, PRIOR_CHANNELS, k, padding=k // 2, padding_mode='replicate'),
            nn.SiLU(),
        )
        self.readout = None
        if kind in ('hue', 'boundary'):
            self.readout = nn.Conv2d(PRIOR_CHANNELS, 1 if kind == 'hue' else 2, 1)

    def forward(self, rgb, gray=None):
        if self.kind == 'gray':
            cue = gray if gray is not None else gray_map(rgb)
        elif self.kind == 'hue':
            cue = hue_channels(rgb)
        elif self.kind == 'adapt':
            cue = adapt_maps(rgb)
        else:
            cue = boundary_channels(rgb)
        return self.encoder(cue)

    def auxiliary_loss(self, features, low, target):
        """The target never participates in RGB inference or feature extraction."""
        if self.readout is None:
            return features.new_zeros(())
        label = lab_lightness(target.detach())
        prediction = self.readout(features)
        if self.kind == 'hue':
            # Predict a low-range lightness. Equal RGB channels keep their exact value.
            light = torch.lerp(low.amin(1, keepdim=True), low.amax(1, keepdim=True),
                               prediction.sigmoid())
            estimate = contrast_pairs(mean3(light), 3, 2 * CODE)
            desired = contrast_pairs(mean3(label), 3, .04)
        else:
            dx, dy = prediction.tanh().chunk(2, 1)
            estimate = (dx[..., :-1], dy[..., :-1, :])
            desired = contrast_pairs(label, 1, .04)
        return .5 * sum(F.l1_loss(p, t) for p, t in zip(estimate, desired))
