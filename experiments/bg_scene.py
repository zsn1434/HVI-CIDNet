"""BG Scene. Matched global/region gain estimation and RGB vs HVI placement."""

import json
import math
from typing import NamedTuple

import torch

from experiments import bg_relation, runner
from experiments.scene_calibration import (
    Calibration,
    SceneGain,
    adjusted_state,
    calibration_loss,
    i2_weights,
)

VARIANT = 'bg_scene'
GROUPS = {
    'i2_additive': (None, 'off'),
    'scalar_rgb': ('scalar', 'rgb'),
    'cnn_rgb': ('cnn', 'rgb'),
    'scene_rgb': ('scene', 'rgb'),
    'scene_i': ('scene', 'i'),
    'scene_hv': ('scene', 'hv'),
    'scene_hvi': ('scene', 'hvi'),
}


class Result(NamedTuple):
    rgb: torch.Tensor
    preview: torch.Tensor | None
    calibration: Calibration | None


class SceneCIDNet(bg_relation.RelationCIDNet):
    def __init__(self, group='scene_rgb'):
        if group not in GROUPS:
            raise ValueError(f'Unknown scene group {group}')
        super().__init__('i2_additive')
        self.group = group
        self.mode, self.apply_at = GROUPS[group]
        if self.mode:
            self.calibrator = SceneGain(self.mode)

    def restore(self, hvi, proposal, beta, low):
        state, _ = self.coarse_state(hvi, proposal, beta, low)
        preview = calibration = None
        if self.mode:
            with torch.no_grad():
                preview = self.decode_color(state, beta, apply_gates=False)
            calibration = self.calibrator(low, preview)
            if self.apply_at != 'rgb':
                state = adjusted_state(self, state, preview, calibration.gain, self.apply_at)
        refined, _ = self.fine_state(hvi, state, beta, low)
        rgb = self.decode_color(refined, beta)
        if self.apply_at == 'rgb':
            # Apply the same gain once and preserve the dataset's output ceiling.
            ceiling = self.trans.alpha if self.trans.gated2 else 1.0
            rgb = (rgb * calibration.gain).clamp(0.0, ceiling)
        return Result(rgb, preview, calibration)


def options(parser):
    parser.add_argument('--group', choices=GROUPS)
    parser.add_argument(
        '--calibration-weight',
        type=float,
        default=0.01,
        help='Weight for log gain regression. Set to zero for reconstruction only.',
    )
    parser.add_argument(
        '--apply-at',
        choices=('rgb', 'i', 'hv', 'hvi'),
        help='Eval only. Change placement for a fixed scene_* checkpoint.',
    )
    parser.add_argument('--diagnostics', action='store_true', help='Print fixed-checkpoint gains at eval.')


def setup_run(model, args, config, validation):
    if args.command == 'train':
        if args.apply_at or args.diagnostics:
            raise ValueError('--apply-at and --diagnostics require eval')
        if not math.isfinite(args.calibration_weight) or args.calibration_weight < 0:
            raise ValueError('--calibration-weight must be finite and nonnegative')
        if not any((args.l1_weight, args.ssim_weight, args.edge_weight, args.perceptual_weight)):
            raise ValueError('Enable a reconstruction loss, e.g. --l1-weight 1 when disabling VGG on Real')
    elif args.apply_at:
        if model.mode != 'scene':
            raise ValueError('Placement comparisons require a scene_* checkpoint')
        model.apply_at = args.apply_at
    print(f'{model.group} estimator={model.mode} placement={model.apply_at}', flush=True)


def moments(cal):
    g = cal.gain.detach().double().flatten(1)
    disagreement = cal.estimates.detach().double().std(1, unbiased=False).mean(1, keepdim=True)
    return torch.cat((g, g.square(), disagreement, torch.ones_like(disagreement)), 1).sum(0)


def summarize(totals):
    n = totals[-1]
    mean = totals[:3] / n
    std = (totals[3:6] / n - mean.square()).clamp_min(0.0).sqrt()
    return dict(gain_rgb_mean=mean.tolist(), gain_rgb_std=std.tolist(), vote_log_std=(totals[-2] / n).item())


def backward(model, low, target, objective, args):
    result = model.predict(*model.input_features(low))
    loss = sum(objective(model, result.rgb, target))
    if result.calibration is not None:
        if args.calibration_weight:
            aux = calibration_loss(result.calibration, result.preview, target, model.mode)
            loss = loss + args.calibration_weight * aux
        bg_relation.accumulate(model.epoch_stats, {'gain': moments(result.calibration)})
    loss.backward()
    return loss.detach()


def after_epoch(model, args, epoch):
    stats = model.epoch_stats.pop('gain', None)
    return {} if stats is None else summarize(stats)


def evaluation_predictor(model, pairs, device, args):
    if not args.diagnostics or model.mode is None:
        return None
    totals = {}

    def predict(low, index):
        result = model.predict(*model.input_features(low))
        cal = result.calibration
        bg_relation.accumulate(totals, {'gain': moments(cal)})
        row = dict(
            group=model.group,
            apply_at=model.apply_at,
            image=pairs.pairs[index][0].name,
            gain_rgb=cal.gain.flatten().tolist(),
            effective_weights=i2_weights(cal.gain).flatten().tolist(),
            votes=cal.estimates[0].exp().tolist(),
            weights=cal.weights[0].tolist(),
        )
        print(json.dumps(row), flush=True)
        if index + 1 == len(pairs):
            print(json.dumps(dict(images=len(pairs), **summarize(totals['gain']))))
        return result.rgb

    return predict


if __name__ == '__main__':
    runner.main(
        VARIANT,
        SceneCIDNet,
        backward,
        options,
        setup_run=setup_run,
        model_keys=('group',),
        resume_keys=('calibration_weight',),
        after_epoch=after_epoch,
        evaluation_predictor=evaluation_predictor,
    )
