"""Coarse exposure and progressive decoder heads for the I2 + Hue experiments."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import resize


def zero_output(width, channels, *, bias=True):
    head = nn.Conv2d(width, channels, 1, bias=bias)
    nn.init.zeros_(head.weight)
    if bias:
        nn.init.zeros_(head.bias)
    return head


class ContextBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


def stage(inputs, width, outputs, *, bias=True):
    return nn.Sequential(nn.Conv2d(inputs, width, 1), nn.SiLU(),
                         ContextBlock(width), ContextBlock(width),
                         zero_output(width, outputs, bias=bias))


class MultiscaleExposure(nn.Module):
    """Correct the coarse I with a free deep update and two mean-free refinements."""
    def __init__(self):
        super().__init__()
        self.deep = stage(2 * 144 + 2, 72, 1)
        self.region = stage(2 * 72 + 3, 56, 1, bias=False)
        self.local = stage(2 * 36 + 3, 32, 1, bias=False)

    def updates(self, input_i, coarse_i, levels):
        """Return the three cumulative corrections at their native resolutions."""
        deep, quarter, half = levels
        guide = torch.cat((input_i, coarse_i), 1)
        delta = .25 * self.deep(torch.cat((*deep, F.avg_pool2d(guide, 8)), 1)).tanh()
        outputs = [delta]
        for features, head, factor, limit in ((quarter, self.region, 4, .12),
                                              (half, self.local, 2, .06)):
            observed = F.avg_pool2d(guide, factor)
            delta = resize(delta, observed.shape[-2:])
            current = observed[:, 1:] + delta
            step = limit * head(torch.cat((*features, observed, current), 1)).tanh()
            delta = delta + (step - step.mean((-2, -1), keepdim=True))
            outputs.append(delta)
        return outputs

    def forward(self, input_i, coarse_i, levels):
        delta = self.updates(input_i, coarse_i, levels)[-1]
        return resize(delta, coarse_i.shape[-2:])


class ReconstructionStage(nn.Module):
    """Advance the HVI reconstruction and feed its residual into both decoder paths."""
    def __init__(self, channels, width, *, first=False):
        super().__init__()
        self.predict = stage(2 * channels + (3 if first else 6), width, 3)
        # A zero initial state update cannot perturb the pretrained features.
        self.feedback = nn.Conv2d(3, 2 * channels, 1, bias=False)

    def forward(self, features, observed, previous=None):
        # Transport the residual and reintroduce the observation at this scale.
        inputs = (*features, observed)
        if previous is not None:
            previous = resize(previous, observed.shape[-2:])
            inputs = (*inputs, observed + previous)
        step = .15 * self.predict(torch.cat(inputs, 1)).tanh()
        residual = step if previous is None else previous + step
        color, intensity = self.feedback(residual).chunk(2, 1)
        return (features[0] + color, features[1] + intensity), residual
