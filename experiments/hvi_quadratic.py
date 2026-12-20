"""Calibrate a quadratic intensity coordinate on Train, then train plain CIDNet."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from experiments.ay import AdaptiveCoordinateCIDNet
from experiments.runner import Pairs, main, standard_backward
from net.CIDNet import CIDNet
from net.HVI_transform import RGB_HVI


VARIANT = 'hvi_quadratic'
RESUME_KEYS = ('coordinate', 'terms', 'ridge', 'freeze_epochs', 'tune_radius')
FEATURES = ('a', 'b', 'c', 'aa', 'bb', 'cc', 'ab', 'bc', 'ac')


def polynomial(a, b, c):
    return (a, b, c, a*a, b*b, c*c, a*b, b*c, a*c)


def quadratic_log_scale(ray, theta):
    """Evaluate the nine-term polynomial without a full nine-channel feature map."""
    a, b, c = (ray - 1).split(1, dim=1)
    t = theta.to(dtype=ray.dtype)
    return (a * (t[0] + t[3]*a + t[6]*b + t[8]*c)
            + b * (t[1] + t[4]*b + t[7]*c) + c * (t[2] + t[5]*c))


def quadratic_scale(ray, theta):
    return quadratic_log_scale(ray, theta).clamp(-math.log(4), math.log(4)).exp()


def pair_gram(low, target, block=8):
    """Per-image Gram of the block-centred log-gain and nine features, RGB uint8."""
    if low.shape != target.shape or low.ndim != 3 or low.shape[-1] != 3:
        raise ValueError('Expected paired RGB images of the same shape')

    def fields(x):
        peak = x.max(-1)
        u = x / np.maximum(peak[..., None], 1)
        return peak, np.stack(polynomial(*(u - 1).transpose(2, 0, 1)), -1)

    h, w = low.shape[:2]
    mx, px = fields(low)
    my, py = fields(target)
    valid = (mx >= 4) & (mx <= 250) & (my >= 4) & (my <= 250)
    log_gain = np.log(np.maximum(my, 1).astype(float) / np.maximum(mx, 1))
    f = np.concatenate((log_gain[..., None], py - px), -1)
    pad = ((0, -h % block), (0, -w % block))
    mask = np.pad(valid, pad)
    shape = (mask.shape[0] // block, block, mask.shape[1] // block, block)
    v = mask.reshape(*shape, 1)
    z = np.pad(f, pad + ((0, 0),)).reshape(*shape, 10)
    count = v.sum((1, 3), keepdims=True)
    mean = (z * v).sum((1, 3), keepdims=True) / count.clip(min=1)
    centered = (z - mean)[(v & (count >= 2))[..., 0]]
    if not len(centered):
        return None
    return (centered.T @ centered) / len(centered)


def fit_theta(gram, ridge, terms=9):
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('ridge must be positive and finite')
    if terms not in (3, 6, 9):
        raise ValueError('Use 3, 6 or 9 terms')
    active = slice(1, terms + 1)
    theta = np.zeros(9)
    theta[:terms] = np.linalg.solve(gram[active, active] + ridge * np.eye(terms), -gram[active, 0])
    return theta


def leave_one_out(grams, ridge):
    """Compare coordinate families on held-out training pairs, without network inference."""
    if len(grams) < 2:
        return None
    total = grams.sum(0)
    errors = {'max': grams[:, 0, 0]}
    for terms in (3, 6, 9):
        values = []
        for held_out in grams:
            train = (total - held_out) / (len(grams) - 1)
            v = np.r_[1., fit_theta(train, ridge, terms)]
            values.append(v @ held_out @ v)
        errors[str(terms)] = np.asarray(values)
    return dict(mse={k: float(v.mean()) for k, v in errors.items()},
                wins_nine_vs={k: int((errors['9'] < v).sum()) for k, v in errors.items() if k != '9'})


def calibrate(pairs, ridge, terms=9):
    """Stream the unaugmented training split. Each usable image has equal weight."""
    def read(path):
        with Image.open(path) as im:
            return np.asarray(im.convert('RGB'))

    grams = []
    for low, high in pairs:
        gram = pair_gram(read(low), read(high))
        if gram is not None:
            grams.append(gram)
    if not grams:
        raise ValueError('No valid training blocks. Check RGB range and training pairs.')
    gram = np.mean(grams, axis=0)
    theta = fit_theta(gram, ridge, terms)
    if not np.isfinite(theta).all():
        raise ValueError('Non-finite brightness coefficients')
    # Resample whole images, not individual correlated pixels. For diagnostics only.
    rng = np.random.default_rng(42)
    draws = np.asarray(grams)
    bootstrap = np.stack([fit_theta(draws[rng.integers(len(draws), size=len(draws))].mean(0), ridge, terms)
                          for _ in range(200)])
    v = np.r_[1., theta]
    return dict(features=FEATURES, terms=terms, theta=theta.tolist(), paired_images=len(pairs),
                usable_images=len(grams), bootstrap_std=bootstrap.std(axis=0).tolist(),
                bootstrap_95=np.quantile(bootstrap, [.025, .975], axis=0).tolist(),
                leave_one_out=leave_one_out(draws, ridge),
                block=8, ridge=ridge, train_mse_max=float(gram[0, 0]),
                train_mse_fit=float(v @ gram @ v))


class QuadraticCIDNet(CIDNet):
    # AY's saturation/hue inverse returns a direction with maximum RGB channel 1.
    rgb_ray = AdaptiveCoordinateCIDNet.rgb_ray
    radius = AdaptiveCoordinateCIDNet.radius

    def __init__(self):
        super().__init__()
        self.register_buffer('theta0', torch.zeros(9))
        self.register_buffer('active', torch.ones(9), persistent=False)
        self.delta = nn.Parameter(torch.zeros(9), requires_grad=False)
        self.coordinate = 'fixed'
        self.tune_radius = .05
        # Keep both supervision domains independent of the learned coordinates.
        self.reference = RGB_HVI()
        del self.reference.density_k
        self.reference.register_buffer('density_k', torch.tensor([.2]))

    def theta(self):
        if self.coordinate == 'scratch':
            return self.active * self.delta
        if self.coordinate == 'tune':
            return self.theta0 + self.active * self.tune_radius * self.delta.tanh()
        return self.theta0

    def scale(self, ray):
        if self.coordinate == 'max':
            return torch.ones_like(ray[:, :1])
        return quadratic_scale(ray, self.theta())

    def encode(self, rgb):
        base = self.trans.HVIT(rgb)
        peak = base[:, 2:]
        ray = rgb / torch.where(peak > 0, peak, torch.ones_like(peak))
        light = peak * self.scale(ray)
        color = base[:, :2] * (self.radius(light) / self.radius(peak))
        return torch.cat((color, light), 1)

    def input_features(self, rgb):
        hvi = self.encode(rgb)
        return hvi, self.encode_intensity_input(rgb, hvi[:, 2:])

    def output_color(self, state, hv_features=None):
        # J can exceed one even for in-gamut RGB. Only clamp the radius argument.
        light = state[:, 2:].clamp_min(0.)
        color = state[:, :2].clamp(-1, 1) / self.radius(light)
        ray = self.rgb_ray(color)
        rgb = (light * ray / self.scale(ray)).clamp(0, 1)
        return rgb * self.trans.alpha if self.trans.gated2 else rgb

    def HVIT(self, rgb):
        return self.reference.HVIT(rgb)


def options(parser):
    parser.add_argument('--coordinate', choices=('max', 'fixed', 'tune', 'scratch'), default='fixed')
    parser.add_argument('--terms', type=int, choices=(3, 6, 9), default=9)
    parser.add_argument('--ridge', type=float, default=1e-5)
    parser.add_argument('--freeze-epochs', type=int, default=20, help='Initial frozen epochs for tune')
    parser.add_argument('--tune-radius', type=float, default=.05, help='Per-coefficient change bound for tune')


def configure(model, config):
    if not 0 < config['tune_radius'] <= 1 or config['freeze_epochs'] < 0:
        raise ValueError('Expected 0 < tune-radius <= 1 and freeze-epochs >= 0')
    if config['ridge'] <= 0 or not math.isfinite(config['ridge']):
        raise ValueError('ridge must be positive and finite')
    model.coordinate = config['coordinate']
    model.active.fill_(1.)
    model.active[config.get('terms', 9):].zero_()
    model.tune_radius = config['tune_radius']
    model.delta.requires_grad_(model.coordinate == 'scratch')


def prepare(model, args):
    if args.val_dir and args.train_dir.resolve() == args.val_dir.resolve():
        raise ValueError('Use distinct train and validation splits')
    if model.coordinate not in ('fixed', 'tune'):
        return
    if model.coordinate == 'tune' and args.freeze_epochs >= args.epochs:
        raise ValueError('For tune, set --freeze-epochs lower than --epochs')
    stats = calibrate(Pairs(args.train_dir).pairs, args.ridge, args.terms)
    model.theta0.copy_(model.theta0.new_tensor(stats['theta']))
    out = args.out or Path('results/experiments') / args.train_dir.parent.name / VARIANT
    (out / 'calibration.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats), flush=True)


def before_epoch(model, args, epoch):
    if model.coordinate == 'tune':
        model.delta.requires_grad_(epoch > args.freeze_epochs)
    if epoch == 1 or epoch == args.freeze_epochs + 1 or epoch % args.eval_every == 0:
        print(json.dumps(dict(epoch_start=epoch, theta=model.theta().detach().cpu().tolist(),
                              trainable=model.delta.requires_grad)), flush=True)


if __name__ == '__main__' and sys.argv[1:2] == ['calibrate']:
    parser = argparse.ArgumentParser(description='Calibrate from paired training images without training CIDNet.')
    parser.add_argument('--train-dir', type=Path, required=True)
    parser.add_argument('--ridge', type=float, default=1e-5)
    parser.add_argument('--terms', type=int, choices=(3, 6, 9), default=9)
    args = parser.parse_args(sys.argv[2:])
    print(json.dumps(calibrate(Pairs(args.train_dir).pairs, args.ridge, args.terms), indent=2))
elif __name__ == '__main__':
    main(VARIANT, QuadraticCIDNet, standard_backward, options, configure=configure,
         prepare_train=prepare, before_epoch=before_epoch, resume_keys=RESUME_KEYS)
