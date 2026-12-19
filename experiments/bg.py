"""Neighbor agreement guides spatial propagation and decoder skip fusion."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, coordinate_pyramid
from experiments.af_backbone import conv, run
from experiments.be import intensity


def complementary_views(rgb, beta, light_fn=intensity):
    phases = F.pixel_unshuffle(rgb, 2).unflatten(1, (3, 4))
    a = (phases[:, :, 0] + phases[:, :, 3]) * 0.5
    b = (phases[:, :, 1] + phases[:, :, 2]) * 0.5

    return coordinates(a, beta, light_fn), coordinates(b, beta, light_fn)


def coordinates(rgb, beta, light_fn=intensity):
    return torch.cat((light_fn(rgb, beta), rgb[:, :1] - rgb[:, 1:2], rgb[:, 2:] - rgb[:, 1:2]), 1)


def common_contrast(a, b):
    return torch.where(a * b > 0, torch.minimum(a.abs(), b.abs()), 0.)


def conductance(a, b, scale):
    # An edge common to the two views blocks transport in proportion to its contrast.
    # Disagreeing signs contribute zero. Use identical treatment at both ends of an edge.
    def edge_weights(da, db):
        common = common_contrast(da, db)
        return torch.exp(-(common * scale).sum(1, keepdim=True))

    return (edge_weights(a[..., 1:] - a[..., :-1], b[..., 1:] - b[..., :-1]),
            edge_weights(a[..., 1:, :] - a[..., :-1, :], b[..., 1:, :] - b[..., :-1, :]))


def diffuse(features, weights):
    wx, wy = weights
    dx = wx * (features[..., 1:] - features[..., :-1])
    dy = wy * (features[..., 1:, :] - features[..., :-1, :])
    flow = F.pad(dx, (0, 1)) - F.pad(dx, (1, 0)) + F.pad(dy, (0, 0, 0, 1)) - F.pad(dy, (0, 0, 1, 0))
    return features + 0.24 * flow


class PropagationCIDNet(coordinate_pyramid.CoordinatePyramid):
    def __init__(self):
        super().__init__()
        self.edge_scale = nn.Parameter(torch.tensor([10., 4., 4.]).view(1, 3, 1, 1))
        self.uniform_edges = False
        self.analysis = nn.Sequential(conv(144, 80), nn.SiLU(), conv(80, 80, 3))
        self.propagated = conv(80, 144)

    def half_evidence(self, rgb, beta):
        return complementary_views(rgb, beta)

    def propagation_weights(self, a, b, *extra):
        return conductance(F.avg_pool2d(a, 2), F.avg_pool2d(b, 2), F.softplus(self.edge_scale))


class AgreementCIDNet(PropagationCIDNet):
    def __init__(self):
        super().__init__()
        self.blind_skip = False
        self.coarse_enabled = True
        self.fine_enabled = True
        self.prior = nn.Sequential(conv(144, 72, 3), nn.SiLU(), conv(72, 72 * 4), nn.PixelShuffle(2))
        self.skip_weight = nn.Sequential(conv(8, 32, 3), nn.SiLU(), nn.Conv2d(32, 72, 1))
        nn.init.constant_(self.skip_weight[-1].bias, 1.)

    def half_to_quarter(self, hv, light, guide):
        a, b, *extra = self.half_evidence(*guide)
        disagreement = (a - b).abs()
        deep_hv, deep_light, _ = self.down_to_quarter(hv, light)
        if self.encoder_enabled:
            weights = self.propagation_weights(a, b, *extra)
            if self.uniform_edges:
                weights = tuple(torch.ones_like(w) for w in weights)
            joint = torch.cat((deep_hv, deep_light), 1)
            features = self.analysis(joint)
            smooth = diffuse(diffuse(features, weights), weights)
            update_hv, update_light = self.propagated(smooth - features).chunk(2, 1)
            deep_hv, deep_light = deep_hv + update_hv, deep_light + update_light
        return deep_hv, deep_light, (hv, light, (a + b) * 0.5, disagreement, *extra)

    def skip_logits(self, shallow, prior, mean, disagreement, *extra):
        color_res, light_res = (shallow - prior).chunk(2, 1)
        if self.blind_skip:
            disagreement = torch.zeros_like(disagreement)
        evidence = torch.cat((mean, disagreement, color_res.abs().mean(1, keepdim=True),
                              light_res.abs().mean(1, keepdim=True)), 1)
        return self.skip_weight(evidence)

    def refine_skip(self, shallow, fused, disagreement, *extra):
        return fused

    def up_to_half(self, hv, light, skip):
        hv_skip, light_skip, mean, disagreement, *extra = skip
        if self.decoder_enabled:
            prior = self.prior(torch.cat((hv, light), 1))
            shallow = torch.cat((hv_skip, light_skip), 1)
            keep = self.skip_logits(shallow, prior, mean, disagreement, *extra).sigmoid()
            fused = prior + keep * (shallow - prior)
            hv_skip, light_skip = self.refine_skip(shallow, fused, disagreement, *extra).chunk(2, 1)
        return super().up_to_half(hv, light, (hv_skip, light_skip))

    def coarse_residual(self, hvi, residual):
        if not self.coarse_enabled:
            return residual
        return super().coarse_residual(hvi, residual)

    def refine_residual(self, hvi, residual):
        if not self.fine_enabled:
            return self.coarse_residual(hvi, residual)
        return super().refine_residual(hvi, residual)


def backward(model, low, small, target, objective, args):
    hvi, stem, beta, rgb = model.input_features(low, small)
    state = model.predict_state(hvi, stem, beta, rgb)
    loss = sum(objective(model, model.decode_color(state, beta), target))
    if args.preclamp_i_weight:
        target_light = intensity(target, beta.detach())
        loss = loss + args.preclamp_i_weight * F.smooth_l1_loss(state[:, 2:3], target_light)
    loss.backward()
    return loss.detach()


def options(parser):
    coordinate_pyramid.options(parser)
    parser.add_argument('--uniform-edges', action='store_true')
    parser.add_argument('--blind-skip', action='store_true')
    parser.add_argument('--preclamp-i-weight', type=float,
                        help='Smooth L1 weight on brightness before RGB decoding (off by default)')


def original_bg_options(parser):
    options(parser)
    parser.add_argument('--no-coarse-head', action='store_true', default=None,
                        help='Bypass the half-resolution residual correction')
    parser.add_argument('--no-fine-head', action='store_true', default=None,
                        help='Bypass the full-resolution residual correction')


def configure(model, config):
    coordinate_pyramid.configure(model, config)
    weight = config.get('preclamp_i_weight')
    if weight is not None and (not math.isfinite(weight) or weight < 0):
        raise ValueError('--preclamp-i-weight must be finite and nonnegative')
    model.uniform_edges = config['uniform_edges']
    model.blind_skip = config['blind_skip']
    model.coarse_enabled = not config.get('no_coarse_head')
    model.fine_enabled = not config.get('no_fine_head')


CONFIG_KEYS = (*coordinate_pyramid.CONFIG_KEYS, 'uniform_edges', 'blind_skip', 'preclamp_i_weight')


if __name__ == '__main__':
    run('bg', AgreementCIDNet, original_bg_options, configure, (*CONFIG_KEYS, 'no_coarse_head', 'no_fine_head'),
        backward=backward, dataset=ay.ContextCrops)
