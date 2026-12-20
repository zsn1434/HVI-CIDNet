"""Fit a global nine-term intensity with the same graph used to restore log gain."""
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments import exposure_graph as graph
from experiments import hvi_quadratic as q9
from experiments.runner import Pairs, main

VARIANT = 'hvi_joint'
GROUPS = ('g1', 'g2', 'g3', 'g4', 'g5')
REFIT = ('g2', 'g3', 'g4')
RESUME_KEYS = ('group', 'calibration_count', 'calibration_crop', 'calibration_seed',
               'calibration_sha256', 'ridge', 'graph_steps', 'graph_lambda',
               'raw_weight', 'budget_weight', 'warmup_epochs', 'finetune_epochs')


def options(parser):
    parser.add_argument('--group', type=str.lower, choices=GROUPS, default='g3',
                        help='g1 fixed, g2 detached, g3 joint, g4 mismatched, g5 directly trained')
    parser.add_argument('--calibration-count', type=int, default=8)
    parser.add_argument('--calibration-crop', type=int, default=128)
    parser.add_argument('--calibration-seed', type=int, default=42)
    parser.add_argument('--ridge', type=float, default=1.e-5)
    parser.add_argument('--graph-steps', type=int, default=4)
    parser.add_argument('--graph-lambda', type=float, default=1.)
    parser.add_argument('--raw-weight', type=float, default=.05)
    parser.add_argument('--budget-weight', type=float, default=.1)
    parser.add_argument('--warmup-epochs', type=int, help='Default: floor(epochs/10)')
    parser.add_argument('--finetune-epochs', type=int, help='Default: floor(epochs/10)')
    parser.add_argument('--diagnose-every', type=int, default=0,
                        help='Inspect the graph gradient via the solve on the first batch every N epochs')


def configure(model, config):
    for name in ('ridge', 'graph_lambda', 'raw_weight', 'budget_weight'):
        value = config[name]
        if not math.isfinite(value) or value < 0 or (value == 0 and name in ('ridge', 'graph_lambda')):
            raise ValueError(f'Invalid {name}')
    if config['graph_steps'] < 1 or config['calibration_crop'] < 2:
        raise ValueError('Need at least one graph step and a calibration crop of at least two pixels')
    if config['calibration_count'] < (2 if config['group'] == 'g4' else 1):
        raise ValueError('Need calibration images (at least two for g4)')
    model.steps = config['graph_steps']
    model.strength = config['graph_lambda']


def phase_lengths(args):
    warm = args.epochs // 10 if args.warmup_epochs is None else args.warmup_epochs
    fine = args.epochs // 10 if args.finetune_epochs is None else args.finetune_epochs
    if min(warm, fine, args.diagnose_every) < 0 or warm + fine >= args.epochs:
        raise ValueError('Use nonnegative intervals and reserve at least one joint epoch')
    return warm, fine


def coordinate(rgb, theta):
    peak = rgb.amax(1, keepdim=True)
    ray = rgb / torch.where(peak > 0, peak, 1.)
    log_scale = q9.quadratic_log_scale(ray, theta)
    return peak * log_scale.clamp(-math.log(4), math.log(4)).exp(), log_scale


class JointCIDNet(q9.QuadraticCIDNet):
    def __init__(self):
        super().__init__()
        self.graph = graph.ExposureGraph()
        self.steps, self.strength = 4, 1.
        # The current post-update coordinate is enough for inference, including G5.
        self.register_buffer('fitted', torch.zeros(9))

    def theta(self):
        return self.fitted

    def output_color(self, state, hv_features=None):
        # CIDNet.enhance adds the input HVI. Expose that state to the log-gain decoder.
        return state

    def restore(self, low, theta):
        edges = self.graph(self.HVIT(low))
        base = self.trans.HVIT(low)
        light, log_scale = coordinate(low, theta)
        chroma = base[:, :2] / self.radius(base[:, 2:])
        hvi = torch.cat((chroma * self.radius(light), light), 1)
        residual = self.enhance(hvi, self.encode_intensity_input(low, light)) - hvi
        # Decode hue/saturation independently of the chosen gain. No free RGB bypass.
        ray = self.rgb_ray(chroma + residual[:, :2])
        limit = math.log(256.)
        raw = limit * (residual[:, 2:] / limit).tanh()
        gain = graph.share(raw, edges, self.steps, self.strength)
        scale = q9.quadratic_scale(ray, theta)
        # At exact black a multiplicative model needs a small, fixed starting value.
        source = torch.where(light > 0, light, 1/255)
        rgb = (source * gain.exp() * ray / scale).clamp(0, 1)
        if self.trans.gated2:
            rgb = rgb * self.trans.alpha
        return rgb, raw, gain, edges, log_scale

    def forward(self, low):
        return self.restore(low, self.fitted)[0]


def select_support(train, args):
    """Deterministic, disjoint support and query pairs. No random augmentation on support."""
    count, size = args.calibration_count, args.calibration_crop
    if len(train) <= count:
        raise ValueError('Use fewer calibration pairs than the number of training images')
    rng = random.Random(args.calibration_seed)
    order = list(range(len(train)))
    rng.shuffle(order)
    source = Pairs(args.train_dir)
    selected, crops, metadata, grams = set(), [], [], []
    for idx in order:
        x, y = source[idx]
        h, w = x.shape[-2:]
        if min(h, w) < size:
            continue
        # Prefer crops with many usable centers. A crop with no usable center is skipped.
        candidates = []
        for _ in range(8):
            i, j = rng.randrange(h-size+1), rng.randrange(w-size+1)
            xx, yy = (v[:, i:i+size, j:j+size] for v in (x, y))
            valid = graph.valid_centers(xx[None], yy[None], args.graph_steps)
            candidates.append((valid.sum().item(), i, j, xx, yy))
        n, i, j, xx, yy = max(candidates, key=lambda item: item[0])
        if n == 0:
            continue
        gram = q9.pair_gram(*(v.permute(1, 2, 0).mul(255).round().byte().numpy() for v in (xx, yy)))
        if gram is None:
            continue
        grams.append(gram)
        crops.append((xx.contiguous(), yy.contiguous()))
        selected.add(idx)
        metadata.append(dict(low=source.pairs[idx][0].name, target=source.pairs[idx][1].name,
                             top=i, left=j, size=size, valid_centers=n))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f'Only {len(selected)} usable calibration images. Check the crop, masks or count.')
    train.pairs = [pair for idx, pair in enumerate(train.pairs) if idx not in selected]
    anchor = q9.fit_theta(np.mean(grams, axis=0), args.ridge)
    return (*map(torch.stack, zip(*crops)), anchor, metadata)


class JointTraining:
    """Owns the training-only support crops. Checkpoints never contain support images."""
    def dataset(self, args):
        self.warm, self.fine = phase_lengths(args)
        if args.val_dir and args.train_dir.resolve() == args.val_dir.resolve():
            raise ValueError('Use distinct train and validation splits')
        train = Pairs(args.train_dir, args.crop, full_image_training=args.crop == 0)
        if args.val_dir:
            train_paths = {p.resolve() for pair in train.pairs for p in pair}
            if any(p.resolve() in train_paths for pair in Pairs(args.val_dir).pairs for p in pair):
                raise ValueError('A training image is also present in validation')
        x, y, self.anchor, self.metadata = select_support(train, args)
        digest = hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode())
        for batch in (x, y):
            digest.update(batch.numpy().tobytes())
        args.calibration_sha256 = digest.hexdigest()
        if args.group in REFIT:
            self.support = x.to(args.device)
            self.columns = graph.calibration_columns(self.support, y.to(args.device))
            self.valid = graph.valid_centers(x, y, args.graph_steps).to(args.device)
        return train

    def prepare(self, model, args):
        model.theta0.copy_(model.theta0.new_tensor(self.anchor))
        model.fitted.copy_(model.theta0)
        out = args.out or Path('results/experiments') / args.train_dir.parent.name / VARIANT
        stats = dict(theta0=self.anchor.tolist(), pairs=self.metadata, sha256=args.calibration_sha256)
        (out / 'calibration.json').write_text(json.dumps(stats, indent=2) + '\n')

    def before_epoch(self, model, args, epoch):
        self.phase = ('warmup' if epoch <= self.warm else
                      'finetune' if epoch > args.epochs - self.fine else 'joint')
        model.graph.requires_grad_(self.phase != 'finetune')
        model.delta.requires_grad_(self.phase == 'joint' and args.group == 'g5')
        if self.phase == 'joint' and args.group in REFIT and not hasattr(self, 'guide'):
            self.guide = model.HVIT(self.support)
        self.totals = None
        self.count = 0
        self.diagnostics = {}
        self.diagnose = (args.diagnose_every and epoch % args.diagnose_every == 0
                         and self.phase == 'joint' and args.group in ('g3', 'g4'))

    def solve(self, model, args):
        if self.phase != 'joint':
            return model.fitted
        if args.group == 'g1':
            return model.theta0
        if args.group == 'g5':
            return model.theta0 + model.delta
        with torch.set_grad_enabled(torch.is_grad_enabled() and args.group != 'g2'):
            edges = model.graph(self.guide)
            if args.group == 'g4':
                # Shift support graphs only. Query graphs always match their own input.
                edges = tuple(w.roll(1, dims=0) for w in edges)
            gram = graph.residual_gram(self.columns, self.valid, edges, model.steps, model.strength)
            return graph.fit_coordinate(gram, model.theta0, args.ridge)

    def backward(self, model, low, target, objective, args):
        theta = self.solve(model, args)
        output, raw, gain, edges, log_scale = model.restore(low, theta)
        loss = sum(objective(model, output, target))
        with torch.no_grad():
            source = coordinate(low, theta)[0].clamp_min(1.e-8)
            desired = coordinate(target, theta)[0].clamp_min(1.e-8).log() - source.log()
            valid = graph.valid_centers(low, target)
            denom = valid.sum().clamp_min(1)
        raw_loss = (F.smooth_l1_loss(raw, desired, reduction='none') * valid).sum() / denom
        # Use the same random signs for the learned and reference graphs.
        probe = torch.empty_like(raw).bernoulli_(.5).mul_(2).sub_(1)
        ref_edges = tuple(torch.full_like(w, .5) for w in edges)
        trace = graph.trace_estimate(probe, edges, model.steps, model.strength)
        reference = graph.trace_estimate(probe, ref_edges, model.steps, model.strength)
        budget = (trace - reference).square().mean()
        loss = loss + args.raw_weight * raw_loss + args.budget_weight * budget
        if self.diagnose:
            theta.retain_grad()
        loss.backward(retain_graph=bool(self.diagnose))
        if self.diagnose:
            params = list(model.graph.parameters())
            indirect = torch.autograd.grad(theta, params, theta.grad)
            self.diagnostics = dict(
                solve_grad_norm=sum(g.square().sum() for g in indirect).sqrt().item(),
                direct_grad_norm=sum((p.grad-g).square().sum() for p, g in zip(params, indirect)).sqrt().item())
            self.diagnose = False
        with torch.no_grad():
            stats = torch.stack((raw_loss, budget, trace.mean(), valid.float().mean(),
                                 ((raw-desired).abs()*valid).sum() / denom,
                                 ((gain-desired).abs()*valid).sum() / denom,
                                 (log_scale.abs() > math.log(4)).float().mean())) * len(low)
            self.totals = stats if self.totals is None else self.totals + stats
            self.count += len(low)
        return loss.detach()

    @torch.no_grad()
    def after_epoch(self, model, args, epoch):
        if self.phase == 'joint':
            model.fitted.copy_(self.solve(model, args))
        if not torch.isfinite(model.fitted).all():
            raise FloatingPointError('Non-finite fitted intensity coordinate')
        names = ('raw_loss', 'budget_loss', 'graph_trace', 'valid_fraction',
                 'raw_gain_mae', 'shared_gain_mae', 'input_scale_clipped')
        return dict(zip(names, (self.totals / self.count).tolist()), phase=self.phase,
                    theta=model.fitted.tolist(), **self.diagnostics)


if __name__ == '__main__':
    training = JointTraining()
    main(VARIANT, JointCIDNet, training.backward, options, configure=configure,
         train_dataset=training.dataset, prepare_train=training.prepare,
         before_epoch=training.before_epoch, after_epoch=training.after_epoch, resume_keys=RESUME_KEYS)
