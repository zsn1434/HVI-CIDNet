"""Matched brightness coordinates and input-guided coarse/fine order corrections."""
import json
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, runner
from experiments.af_backbone import resize
from experiments.bg_coarse_fine import expand_blocks, intensity_adapter
from experiments.bg_order import CODE, STEP, OrderGuide, PairVotes, center_ring, relative_peak, ring_alpha, saturation
from experiments.bg_texture import remove_block_mean

VARIANT = 'bg_relation'


class Design(NamedTuple):
    coordinate: str
    coarse: bool = False
    fine: bool = False
    stem: str = 'plain'


GROUPS = {
    'max_additive':        Design('max'),
    'y_additive':          Design('y'),
    'i2_additive':         Design('i2'),
    'shared_y_additive':   Design('shared'),
    'adaptive_y_additive': Design('image'),
    'ring_y_additive':     Design('y', stem='ring'),
    'smooth_y_additive':   Design('y', stem='smooth'),
    'ring_ay_additive':    Design('ring'),
    'i2_coarse':           Design('i2', coarse=True),
    'i2_fine':             Design('i2', fine=True),
    'i2_joint':            Design('i2', coarse=True, fine=True),
    'y_coarse':            Design('y', coarse=True),
    'y_joint':             Design('y', coarse=True, fine=True),
}


class Result(NamedTuple):
    rgb: torch.Tensor
    beta: torch.Tensor | None
    exposure: PairVotes | None
    color: PairVotes | None


class RelationCIDNet(ay.AdaptiveCoordinateCIDNet):
    """BG i2_additive backbone. New pair corrections are zero at initialization."""
    def __init__(self, group='i2_joint'):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        self.design = GROUPS[group]
        mode = self.design.coordinate
        self.beta_mode = 'image' if mode == 'image' else 'fixed'
        if mode != 'image':
            del self.beta_features, self.beta_out
        if mode == 'shared':
            self.shared_logit = nn.Parameter(torch.tensor(-2.))
        self.coarse_guide = intensity_adapter(6)
        self.fine[-1] = nn.Conv2d(self.fine[-1].in_channels, 2, 1)
        nn.init.zeros_(self.fine[-1].weight)
        nn.init.zeros_(self.fine[-1].bias)
        # Draw both sets of initial weights in the same order for the factorial runs.
        if self.design.coarse or self.design.fine:
            exposure_order = OrderGuide(CODE)
            if self.design.coarse:
                self.exposure_order = exposure_order
        if self.design.fine:
            # q_low, q_coarse, hue agreement, low and restored luma.
            self.color_order = OrderGuide(.05, extra_channels=5)
        self.epoch_stats = {}

    def coordinate_beta(self, rgb, small=None):
        mode = self.design.coordinate
        if mode == 'image':
            return self.beta(ay.thumbnail(rgb) if small is None else small)
        if mode == 'shared':
            return self.shared_logit.sigmoid().expand(rgb.size(0), 1, 1, 1)
        if mode == 'ring':
            return 1. - expand_blocks(ring_alpha(rgb))
        return None

    def encode_light(self, rgb, peak, beta):
        if beta is not None:
            return torch.lerp(peak, ay.luma(rgb), beta)
        if self.design.coordinate == 'max':
            return peak
        if self.design.coordinate == 'y':
            return ay.luma(rgb)
        # Keep both value and derivative finite at black.
        q = ay.luma(rgb.square())
        return torch.where(q > 0, torch.where(q > 0, q, 1.).sqrt(), 0.)

    def ray_scale(self, ray, beta):
        return self.encode_light(ray, ray.amax(1, keepdim=True), beta)

    def input_features(self, rgb, small=None):
        beta = self.coordinate_beta(rgb, small)
        hvi = self.encode_color(rgb, beta)
        stem = hvi[:, 2:]
        if self.design.stem == 'ring':
            stem = torch.lerp(stem, rgb.amax(1, keepdim=True), expand_blocks(ring_alpha(rgb)))
        elif self.design.stem == 'smooth':
            _, ring = center_ring(stem)
            stem = .5 * (stem + expand_blocks(ring))
        return hvi, self.encode_intensity_input(rgb, stem), beta, rgb

    def color_update(self, low, hvi, coarse, beta):
        with torch.no_grad():
            rgb = self.decode_color(coarse, beta, apply_gates=False)
            # Unit HV directions are periodic in hue. Neutral colours contribute no direction.
            old = F.normalize(hvi[:, :2], dim=1, eps=1.e-6)
            axis = F.normalize(coarse[:, :2], dim=1, eps=1.e-6)
            agreement = (old * axis).sum(1, keepdim=True)
            cues = torch.cat((relative_peak(low), relative_peak(rgb), agreement,
                              ay.luma(low), ay.luma(rgb)), 1)
            scale = self.radius(coarse[:, 2:])
            radius = torch.linalg.vector_norm(coarse[:, :2], dim=1, keepdim=True)
        delta, votes = self.color_order(saturation(low), saturation(rgb), cues)
        # Change the radius along the estimated hue. Do not copy the low-light hue.
        # Prevent a negative radial step from crossing the origin and reversing hue.
        radial = torch.maximum(scale * resize(delta, low.shape[-2:]), -radius)
        return axis * radial, votes

    def coarse_state(self, hvi, proposal, beta, low):
        draft = hvi + proposal
        pooled = F.avg_pool2d(torch.cat((hvi, proposal), 1), 2)
        delta_hv, delta_i = self.coarse(pooled).split((2, 1), 1)
        delta_i = delta_i + self.coarse_guide(pooled)
        exposure = None
        if self.design.coarse:
            with torch.no_grad():
                draft_y = ay.luma(self.decode_color(draft, beta, apply_gates=False))
            update, exposure = self.exposure_order(ay.luma(low), draft_y)
            delta_i = delta_i + update

        size = low.shape[-2:]
        ic = draft[:, 2:] + (expand_blocks(delta_i) + remove_block_mean(resize(delta_i, size)))
        hvc = draft[:, :2] + resize(delta_hv, size)
        return torch.cat((hvc, ic), 1), exposure

    def fine_state(self, hvi, coarse, beta, low):
        hvc, ic = coarse.split((2, 1), 1)
        color = None
        detail = self.fine(torch.cat((hvi, coarse - hvi), 1))
        if self.design.fine:
            update, color = self.color_update(low, hvi, coarse, beta)
            detail = detail + update
        return torch.cat((hvc + detail, ic), 1), color

    def restore(self, hvi, proposal, beta, low):
        coarse, exposure = self.coarse_state(hvi, proposal, beta, low)
        state, color = self.fine_state(hvi, coarse, beta, low)
        rgb = self.decode_color(state, beta)
        return Result(rgb, beta, exposure, color)

    def predict(self, hvi, stem, beta, low):
        _, *features = self.encode_stages(hvi, stem)
        return self.restore(hvi, self.proposal(*features), beta, low)

    def enhance(self, *features):
        return self.predict(*features).rgb


def options(parser):
    parser.add_argument('--group', choices=GROUPS, help='Required for train. Inferred from checkpoint at eval.')
    parser.add_argument('--diagnostics', action='store_true',
                        help='At eval print one JSON record per image and a fixed-checkpoint summary.')
    parser.add_argument('--order-weight', type=float, default=0.,
                        help='Optional training-only weight for GT order labels on supported reversals.')


def setup_run(model, args, config, validation):
    if args.command == 'train':
        if getattr(args, 'diagnostics', False):
            raise ValueError('--diagnostics is for eval only')
        if not any((args.l1_weight, args.ssim_weight, args.edge_weight, args.perceptual_weight)):
            raise ValueError('Enable a reconstruction loss, e.g. --l1-weight 1 when disabling VGG on Real')
        if not math.isfinite(args.order_weight) or args.order_weight < 0:
            raise ValueError('--order-weight must be finite and nonnegative')
    print(f'{model.group}: {model.design}', flush=True)


def train_pairs(args):
    if GROUPS[args.group].coordinate == 'image':
        return ay.ContextCrops(args)
    return runner.Pairs(args.train_dir, args.crop, full_image_training=args.crop == 0)


@torch.no_grad()
def statistics(result):
    counts = {}
    if result.beta is not None:
        # Accumulate in double so that E[beta^2] - E[beta]^2 resolves small changes near 1.
        b = result.beta.double()
        counts['beta'] = torch.stack((b.sum(), b.square().sum(), (b >= .999).sum(), b.new_tensor(b.numel())))
    for name, votes in (('exposure', result.exposure), ('color', result.color)):
        if votes is None:
            continue
        active = votes.active
        # Count only real right/down pairs, not padded borders.
        n, _, h, w = active.shape
        pairs = n * (max(w - STEP, 0) * h + max(h - STEP, 0) * w)
        trusted = (votes.logits.sigmoid() * active).sum()
        counts[name] = torch.stack((active.sum(), trusted.new_tensor(pairs), trusted)).double()
    return counts


def accumulate(totals, counts):
    # Stay on the model device until the epoch ends.
    for key, count in counts.items():
        if key in totals:
            totals[key].add_(count)
        else:
            totals[key] = count.clone()


def summarize(totals):
    values = {}
    for name, counts in totals.items():
        if name == 'beta':
            total, squared, high, n = counts.tolist()
            values['beta_mean'] = total / n
            values['beta_std'] = math.sqrt(max(0., squared / n - (total / n) ** 2))
            values['beta_ge_0999'] = high / n
        else:
            active, pairs, trusted = counts.tolist()
            values[name + '_coverage'] = active / max(1, pairs)
            values[name + '_trust'] = trusted / active if active else None
    return values


def backward(model, low, *args):
    *context, target, objective, options = args
    result = model.predict(*model.input_features(low, *context))
    loss = sum(objective(model, result.rgb, target))
    if options.order_weight:
        if result.exposure is not None:
            loss = loss + options.order_weight * result.exposure.loss(ay.luma(target), 4 * CODE)
        if result.color is not None:
            loss = loss + options.order_weight * result.color.loss(saturation(target), .05)
    accumulate(model.epoch_stats, statistics(result))
    loss.backward()
    return loss.detach()


def after_epoch(model, args, epoch):
    values = summarize(model.epoch_stats)
    model.epoch_stats.clear()
    return values


def evaluation_predictor(model, pairs, device, args):
    if not args.diagnostics:
        return None
    totals = {}

    def predict(low, index):
        result = model.predict(*model.input_features(low))
        counts = statistics(result)
        accumulate(totals, counts)
        filename = pairs.pairs[index][0].name
        print(json.dumps(dict(group=model.group, image=filename, **summarize(counts))))
        if index + 1 == len(pairs):
            print(json.dumps(dict(group=model.group, images=len(pairs), **summarize(totals))))
        return result.rgb

    return predict


if __name__ == '__main__':
    runner.main(VARIANT, RelationCIDNet, backward, options, train_dataset=train_pairs, setup_run=setup_run,
                model_keys=('group',), resume_keys=('order_weight',), after_epoch=after_epoch,
                evaluation_predictor=evaluation_predictor)
