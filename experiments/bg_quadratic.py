"""Original BG with a single nine-term intensity coordinate fitted on Train."""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments import ay, bg, hvi_quadratic
from experiments.af_backbone import run
from experiments.runner import Pairs


VARIANT = 'bg_quadratic'
RESUME_KEYS = ('ridge', 'ay_encoder', 'ay_decoder', 'uniform_edges', 'blind_skip',
               'preclamp_i_weight', 'no_coarse_head', 'no_fine_head')


class QuadraticAgreementCIDNet(bg.AgreementCIDNet):
    def __init__(self):
        # Construct BG first so a paired seed gives identical shared parameters.
        super().__init__()
        del self.beta_features, self.beta_out
        self.beta_mode = 'quadratic'
        self.register_buffer('theta0', torch.zeros(9))

    def beta(self, small):
        # BG passes the coordinate through the same slot to both observations and the decoder.
        return self.theta0

    def ray_scale(self, ray, theta):
        return hvi_quadratic.quadratic_scale(ray, theta)

    def encode_light(self, rgb, peak, theta):
        ray = rgb / torch.where(peak > 0, peak, torch.ones_like(peak))
        return peak * self.ray_scale(ray, theta)

    def target_intensity(self, rgb, theta):
        return self.encode_light(rgb, rgb.amax(1, keepdim=True), theta)

    def half_evidence(self, rgb, theta):
        return bg.complementary_views(rgb, theta, self.target_intensity)

    def decode_color(self, state, theta):
        # J may exceed one even for valid RGB. Clamp only the radius argument and the final RGB.
        light = state[:, 2:].clamp_min(0.)
        color = state[:, :2].clamp(-1, 1) / self.radius(light)
        ray = self.rgb_ray(color)
        rgb = (light * ray / self.ray_scale(ray, theta)).clamp(0, 1)
        return rgb * self.trans.alpha if self.trans.gated2 else rgb


def backward(model, low, small, target, objective, args):
    hvi, stem, theta, rgb = model.input_features(low, small)
    state = model.predict_state(hvi, stem, theta, rgb)
    loss = sum(objective(model, model.decode_color(state, theta), target))
    if args.preclamp_i_weight:
        target_light = model.target_intensity(target, theta)
        loss = loss + args.preclamp_i_weight * F.smooth_l1_loss(state[:, 2:3], target_light)
    loss.backward()
    return loss.detach()


def options(parser):
    parser.add_argument('--ridge', type=float, default=1e-5)
    parser.add_argument('--ay-encoder', action='store_true')
    parser.add_argument('--ay-decoder', action='store_true')
    parser.add_argument('--uniform-edges', action='store_true')
    parser.add_argument('--blind-skip', action='store_true')
    parser.add_argument('--preclamp-i-weight', type=float)
    parser.add_argument('--no-coarse-head', action='store_true', default=None)
    parser.add_argument('--no-fine-head', action='store_true', default=None)


def configure(model, config):
    if not math.isfinite(config['ridge']) or config['ridge'] <= 0:
        raise ValueError('--ridge must be positive and finite')
    bg.configure(model, dict(config, beta_mode='quadratic'))


def prepare(model, args):
    if args.val_dir and args.train_dir.resolve() == args.val_dir.resolve():
        raise ValueError('Use distinct train and validation splits')
    stats = hvi_quadratic.calibrate(Pairs(args.train_dir).pairs, args.ridge, terms=9)
    model.theta0.copy_(model.theta0.new_tensor(stats['theta']))
    out = args.out or Path('results/experiments') / args.train_dir.parent.name / VARIANT
    (out / 'calibration.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    run(VARIANT, QuadraticAgreementCIDNet, options, configure, RESUME_KEYS,
        backward=backward, dataset=ay.ContextCrops, prepare_train=prepare)
