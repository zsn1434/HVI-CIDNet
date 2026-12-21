"""BG Local with a hue-preserving, image-conditioned saturation coordinate."""
import torch
from torch import nn

from experiments import ay, bg_brightness, bg_local
from experiments.bg_local import stable_dtype
from experiments.runner import main

VARIANT = 'bg_local_gamma'


def map_saturation(saturation, exponent):
    """1 - (1 - s)**p, with finite endpoint gradients and exact identity at p=1."""
    s = stable_dtype(saturation).clamp(0., 1.)
    # s - (1-s)*expm1((p-1)*log(1-s)) avoids cancellation near grey.
    # A unit HV vector can measure just below 1 after the radius division.
    # Suppress the correction within roundoff of 1, where inverse powers
    # would amplify that error. This also keeps log(0) out of autograd.
    interior = s < 1. - 2 * torch.finfo(s.dtype).eps
    log_rest = torch.log1p(-torch.where(interior, s, 0.))
    return s - (1. - s) * torch.expm1((stable_dtype(exponent) - 1.) * log_rest)


class GammaLocalCIDNet(bg_local.LocalCIDNet):
    def __init__(self):
        super().__init__()
        # Keep beta_out intact so every BG Local weight can be loaded unchanged.
        self.gamma_out = nn.Conv2d(self.beta_out.in_channels, 1, 1)
        nn.init.zeros_(self.gamma_out.weight)
        nn.init.zeros_(self.gamma_out.bias)

    def encode_color(self, rgb, beta, gamma):
        rgb = stable_dtype(rgb)
        hvi = super().encode_color(rgb, beta)
        # Match RGB_HVI.HVIT's saturation (including its epsilon). Only change
        # the length of the two-vector, preserving hue and the learned D_k(I).
        peak = rgb.amax(1, keepdim=True)
        s = (peak - rgb.amin(1, keepdim=True)) / (peak + 1.e-8)
        scale = map_saturation(s, gamma) / torch.where(s > 0., s, 1.)
        return torch.cat((hvi[:, :2] * torch.where(s > 0., scale, gamma), hvi[:, 2:]), 1)

    def decode_color(self, state, beta, gamma):
        inverse = stable_dtype(gamma).reciprocal()
        return super().decode_color(stable_dtype(state), beta,
                                    inverse_saturation=lambda s: map_saturation(s, inverse))

    def input_features(self, rgb, small=None, *, beta=None):
        small = ay.thumbnail(rgb) if small is None else small
        features = self.beta_features(small)
        if beta is None:
            beta = self.beta_out(features).sigmoid() if self.beta_mode == 'image' else self.beta(small)
        gamma = torch.exp2(stable_dtype(self.gamma_out(features)).tanh())
        hvi = self.encode_color(rgb, beta, gamma)
        stem = self.encode_intensity_input(rgb, hvi[:, 2:])
        return hvi, stem, beta, rgb, gamma

    def enhance(self, hvi, stem, beta, rgb, gamma):
        state = self.predict_state(hvi, stem, beta, rgb)
        return self.decode_color(state, beta, gamma)

    def forward_with_beta(self, rgb, beta):
        # --shuffle-beta must keep each image's own gamma.
        return self.enhance(*self.input_features(rgb, beta=beta))


if __name__ == '__main__':
    main(VARIANT, GammaLocalCIDNet, bg_local.backward, bg_local.local_options,
         configure=bg_local.configure, resume_keys=bg_local.RESUME_KEYS,
         train_dataset=ay.ContextCrops, evaluation_predictor=bg_brightness.evaluation_predictor,
         init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet))
