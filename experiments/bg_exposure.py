"""Use two-scale exposure affinity for BG encoding and coarse I reconstruction."""
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg
from experiments.af_backbone import conv, resize
from experiments.bg_upgrade import directional_evidence
from experiments.runner import main

ABLATIONS = ('fixed_max', 'shared_beta', 'mean_views', 'no_encoder_sharing',
             'bilinear', 'coarse_only', 'fine_only', 'no_heads', 'no_observations', 'no_beta')


def neighboring_pairs(tensor):
    return ((tensor[..., :-1], tensor[..., 1:]),
            (tensor[..., :-1, :], tensor[..., 1:, :]))


class PairAffinity(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = conv(width, 16)
        self.score = nn.Sequential(conv(32, 16), nn.SiLU(), nn.Conv2d(16, 1, 1))

    def forward(self, features):
        # Each undirected edge has one weight, shared by both endpoints.
        return tuple(self.score(torch.cat(((p + q) * 0.5, (p - q).abs()), 1))
                     for p, q in neighboring_pairs(self.embed(features)))


class ExposureAffinity(nn.Module):
    def __init__(self):
        super().__init__()
        # Two 36-channel encoder streams, six view statistics, twelve direction channels.
        self.stem = nn.Sequential(conv(90, 32, 3), nn.SiLU())
        self.down = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.SiLU())
        self.context = nn.Sequential(conv(64, 64, 3), nn.SiLU(), conv(64, 64, 3))
        self.lateral = conv(64, 32)
        self.fuse = nn.Sequential(conv(64, 32), nn.SiLU())
        self.half_scores = PairAffinity(32)
        self.quarter_scores = PairAffinity(64)

    def forward(self, hv, light, a, b, directions):
        half = self.stem(torch.cat((hv, light, (a + b) * 0.5, (a - b).abs(), *directions), 1))
        quarter = self.down(half)
        quarter = quarter + self.context(quarter)
        half_context = resize(self.lateral(quarter), half.shape[-2:])
        half = self.fuse(torch.cat((half, half_context), 1))
        return self.half_scores(half), self.quarter_scores(quarter)


def guided_upsample(correction, weights):
    """Reweight align_corners=False 2× bilinear samples by half-grid affinities."""
    height, width = correction.shape[-2:]
    wx = F.pad(weights[0], (1, 1), value=1.)
    wy = F.pad(weights[1], (0, 0, 1, 1), value=1.)
    horizontal = {-1: wx[..., :-1], 1: wx[..., 1:]}
    vertical = {-1: wy[..., :-1, :], 1: wy[..., 1:, :]}
    padded = F.pad(correction, (1, 1, 1, 1), mode='replicate')
    subpixels = []
    # Each subpixel has one parent, two axial neighbors, and one diagonal neighbor.
    for dy in (-1, 1):
        row = slice(1 + dy, 1 + dy + height)
        for dx in (-1, 1):
            col = slice(1 + dx, 1 + dx + width)
            x, y = horizontal[dx], vertical[dy]
            # The diagonal can be reached by crossing either of two pairs of edges.
            via_x = x * F.pad(y, (1, 1, 0, 0), mode='replicate')[..., col]
            via_y = y * F.pad(x, (0, 0, 1, 1), mode='replicate')[..., row, :]
            diagonal = (via_x + via_y) * 0.5
            value = (9 * correction + 3 * x * padded[..., 1:-1, col]
                     + 3 * y * padded[..., row, 1:-1] + diagonal * padded[..., row, col])
            subpixels.append(value / (9 + 3 * x + 3 * y + diagonal))
    return F.pixel_shuffle(torch.cat(subpixels, 1), 2)


def propagate_twice(features, weights):
    return bg.diffuse(bg.diffuse(features, weights), weights) - features


class ExposureCIDNet(bg.PropagationCIDNet):
    def __init__(self):
        super().__init__()
        self.affinity = ExposureAffinity()
        self.half_strength = nn.Parameter(torch.tensor(-2.))
        self.quarter_strength = nn.Parameter(torch.tensor(-1.))
        self.coarse_strength = nn.Parameter(torch.tensor(-1.))
        self.ablation = None

    def beta(self, small):
        if self.ablation == 'fixed_max':
            # Keep the adaptive HVI implementation and change only the coordinate.
            return small.new_zeros(())
        return super().beta(small)

    def input_features(self, rgb, small=None):
        if self.beta_mode == 'max' and small is None:
            # Native HVI needs no thumbnail. AY supplies a zero coordinate for the observation API.
            small = rgb
        return super().input_features(rgb, small)

    @staticmethod
    def target_intensity(rgb, beta):
        return bg.intensity(rgb, beta)

    def half_to_quarter(self, hv, light, guide):
        if self.ablation == 'no_observations':
            deep_hv, deep_light, skip = self.down_to_quarter(hv, light)
            return deep_hv, deep_light, (skip, None)

        a, b = self.half_evidence(*guide)
        if self.ablation == 'mean_views':
            a = b = (a + b) * 0.5
        half_logits, quarter_logits = self.affinity(hv, light, a, b, directional_evidence(*guide))
        use_encoder_sharing = self.ablation != 'no_encoder_sharing'
        updated_light = light
        if use_encoder_sharing:
            half_weights = tuple(logits.sigmoid() for logits in half_logits)
            updated_light = light.lerp(bg.diffuse(light, half_weights), self.half_strength.sigmoid())
        deep_hv, deep_light, _ = self.down_to_quarter(hv, updated_light)

        edge_weights = self.propagation_weights(a, b)
        features = self.analysis(torch.cat((deep_hv, deep_light), 1))
        update_hv, update_light = self.propagated(propagate_twice(features, edge_weights)).chunk(2, 1)
        if use_encoder_sharing:
            light_weights = tuple(edge.lerp(logits.sigmoid(), self.quarter_strength.sigmoid())
                                  for edge, logits in zip(edge_weights, quarter_logits))
            _, update_light = self.propagated(propagate_twice(features, light_weights)).chunk(2, 1)
        # The standard CIDNet skip uses the original half-resolution features.
        return deep_hv + update_hv, deep_light + update_light, ((hv, light), (half_logits, quarter_logits))

    def restoration_state(self, hvi, hv, light, half_skip, full_skip):
        state, _ = self.restore_with_proposal(hvi, hv, light, half_skip, full_skip)
        return state

    def upsample_coarse(self, coarse, size, logits_by_scale):
        coarse_full = resize(coarse, size)
        if logits_by_scale is None or self.ablation == 'bilinear':
            return coarse_full
        half_logits, _ = logits_by_scale
        guided_light = guided_upsample(coarse[:, 2:], tuple(logits.sigmoid() for logits in half_logits))
        coarse_chroma, coarse_light = coarse_full.split((2, 1), 1)
        coarse_light = coarse_light.lerp(guided_light, self.coarse_strength.sigmoid())
        return torch.cat((coarse_chroma, coarse_light), 1)

    def restore_with_proposal(self, hvi, hv, light, half_skip, full_skip):
        skip, logits_by_scale = half_skip
        proposal = self.proposal(hv, light, skip, full_skip)
        if self.ablation == 'no_heads':
            return hvi + proposal, proposal

        updated = proposal
        if self.ablation != 'fine_only':
            coarse = self.coarse(F.avg_pool2d(torch.cat((hvi, proposal), 1), 2))
            updated = proposal + self.upsample_coarse(coarse, hvi.shape[-2:], logits_by_scale)
        if self.ablation != 'coarse_only':
            updated = updated + self.fine(torch.cat((hvi, updated), 1))
        return hvi + updated, proposal


def affinity_loss(logits_by_scale, correction, temperature):
    terms = []
    for pool, logits_by_direction in zip((2, 4), logits_by_scale):
        regional = F.avg_pool2d(correction, pool)
        for logits, (p, q) in zip(logits_by_direction, neighboring_pairs(regional)):
            sharing = torch.exp(-(p - q).abs() / temperature)
            terms.append(F.binary_cross_entropy_with_logits(logits, sharing))
    return torch.stack(terms).mean()


class ExposureTraining:
    def __init__(self):
        self.teacher = None

    def dataset(self, args):
        if args.teacher_bg is None:
            return ay.ContextCrops(args)
        self.teacher = bg.AgreementCIDNet()
        digest = hashlib.sha256()
        with args.teacher_bg.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
            stream.seek(0)
            checkpoint = torch.load(stream, map_location='cpu')
        if checkpoint.get('variant') != 'bg':
            raise ValueError('--teacher-bg expects a checkpoint from experiments.bg')
        self.teacher.load_state_dict(checkpoint['model'])
        config = {'beta_mode': 'image', 'ay_encoder': False, 'ay_decoder': False,
                  'uniform_edges': False, 'blind_skip': False}
        config.update(checkpoint.get('config', {}))
        bg.configure(self.teacher, config)
        self.teacher.to(args.device).requires_grad_(False).eval()
        args.teacher_sha256 = digest.hexdigest()
        return ay.ContextCrops(args)

    def initialize(self, model, args):
        if self.teacher is not None and not args.init:
            model.load_state_dict(self.teacher.state_dict(), strict=False)

    @torch.no_grad()
    def required_correction(self, low, small, target):
        hvi, stem, beta, rgb = self.teacher.input_features(low, small)
        hvi, hv, light, half_skip, full_skip = self.teacher.encode_stages(hvi, stem, skip_guide=(rgb, beta))
        proposal = self.teacher.proposal(hv, light, half_skip, full_skip)
        return bg.intensity(target, beta) - (hvi[:, 2:] + proposal[:, 2:])

    def backward(self, model, low, small, target, objective, args):
        hvi, stem, beta, rgb = model.input_features(low, small)
        stages = model.encode_stages(hvi, stem, skip_guide=(rgb, beta))
        _, logits_by_scale = stages[3]
        state, proposal = model.restore_with_proposal(*stages)
        loss = sum(objective(model, model.decode_color(state, beta), target))
        target_light = model.target_intensity(target, beta.detach())
        if logits_by_scale is not None:
            if self.teacher is None:
                proposal_light = (hvi[:, 2:] + proposal[:, 2:]).detach()
                correction = target_light - proposal_light
            else:
                correction = self.required_correction(low, small, target)
            loss = loss + args.affinity_weight * affinity_loss(logits_by_scale, correction, args.affinity_temperature)
        region_weight = args.region_mean_weight
        if region_weight is None:
            region_weight = 0.1 if self.teacher is None else 0.
        if region_weight:
            predicted_mean = F.avg_pool2d(state[:, 2:], 4)
            target_mean = F.avg_pool2d(target_light, 4)
            loss = loss + region_weight * F.smooth_l1_loss(predicted_mean, target_mean, beta=0.05)
        if args.preclamp_i_weight:
            loss = loss + args.preclamp_i_weight * F.smooth_l1_loss(state[:, 2:], target_light)
        loss.backward()
        return loss.detach()


def options(parser):
    parser.add_argument('--teacher-bg', type=Path, help='Optional frozen BG reference and warm-start checkpoint')
    parser.add_argument('--ablation', choices=ABLATIONS, help='Run one architectural ablation')
    parser.add_argument('--affinity-weight', type=float, default=0.01)
    parser.add_argument('--affinity-temperature', type=float, default=0.05)
    parser.add_argument('--region-mean-weight', type=float,
                        help='4x4 mean intensity loss weight (default: 0.1 without a teacher, 0 with one)')
    parser.add_argument('--preclamp-i-weight', type=float, default=0.)


def validate_config(model, config):
    for key in ('affinity_weight', 'affinity_temperature'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('region_mean_weight', 'preclamp_i_weight'):
        value = config.get(key)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f'{key} must be finite and nonnegative')
    model.ablation = config.get('ablation')
    model.beta_mode = {'shared_beta': 'shared', 'no_beta': 'max'}.get(model.ablation, 'image')


if __name__ == '__main__':
    training = ExposureTraining()
    main('bg_exposure', ExposureCIDNet, training.backward, options, configure=validate_config,
         resume_keys=('teacher_sha256', 'affinity_weight', 'affinity_temperature', 'preclamp_i_weight',
                      'ablation', 'region_mean_weight'),
         train_dataset=training.dataset, prepare_train=training.initialize)
