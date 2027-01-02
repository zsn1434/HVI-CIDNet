"""Three independent color experiments on top of bg_light_prior/i2_hue_residual."""
import math

import torch

from experiments import bg_hue_reconstruction as shared
from experiments import bg_light_prior, bg_relation, runner
from experiments.af_backbone import resize
from experiments.hue_direction import (ActionHead, ActionTargets, DirectionHeads,
                                       descriptors, evidence, sat_map, split_directions)
from experiments.hue_region import expand, region

VARIANT = 'bg_hue_direction'
GROUPS = ('protect', 'decompose', 'decision')
FIELDS = {
    'protect': ('protection_rate', 'inward_attenuation'),
    'decompose': ('outward_gain', 'inward_gain', 'tangent_gain'),
    'decision': ('p_keep', 'p_weaken', 'p_reverse'),
}


class HueDirectionCIDNet(shared.HueBaseCIDNet):
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        self.readout = 'model'
        self.supervise_actions = True
        if group == 'decompose':
            self.direction = DirectionHeads()
        elif group == 'decision':
            self.direction = ActionHead()

    @torch.no_grad()
    def _record(self, *values):
        if self.training:
            n = values[0].size(0)
            record = torch.stack([v.float().mean() for v in values] +
                                 [values[0].new_ones((), dtype=torch.float32)])
            bg_relation.accumulate(self.epoch_stats, {'direction': record * n})

    def fine_state(self, hvi, coarse, beta, low):
        hv, light = coarse.split((2, 1), 1)
        detail = self.fine(torch.cat((hvi, coarse - hvi), 1))
        size = detail.shape[-2:]

        def state(delta):
            return torch.cat((hv + delta, light), 1)

        if self.readout == 'original':
            return state(detail), None
        band = region(detail)
        if self.readout == 'fixed075':
            return state(detail - .25 * expand(band, size)), None

        parts = split_directions(coarse, band)
        # Internal probes always use the same un-gated RGB coordinate in train/eval.
        # Only the final RGB decode in the inherited restore() applies test gates.
        with torch.no_grad():
            cues = evidence(low, self.decode_color(coarse, beta, apply_gates=False),
                            self.decode_color(state(detail), beta, apply_gates=False))
        if self.group == 'protect':
            active, strength = cues.protection()
            self._record(active, strength)
            change = -resize(strength, band.shape[-2:]).to(band.dtype) * parts.inward
            return state(detail + expand(change, size)), None

        features = descriptors(hvi, coarse, band, parts, cues)
        targets = None
        if self.group == 'decompose':
            change, gains = self.direction(features, parts)
            self._record(*gains.unbind(1))
        else:
            weak, reverse = parts.weaker(), parts.reverse()
            change, logits = self.direction(features, weak, reverse)
            self._record(*logits.detach().softmax(1).unbind(1))
            if self.training and self.supervise_actions:
                # Three uniform actions supply local counterfactual targets without
                # rerunning the backbone. Only the logits need a gradient here.
                with torch.no_grad():
                    candidates = [cues.proposal]
                    for offset in (weak, reverse):
                        rgb = self.decode_color(state(detail + expand(offset, size)), beta,
                                                apply_gates=False)
                        candidates.append(sat_map(rgb))
                targets = ActionTargets(logits, torch.cat(candidates, 1))
        return state(detail + expand(change, size)), targets


def backward(model, low, target, objective, args):
    inputs, features = model.with_prior(low)
    result = model.predict(*inputs)
    loss = bg_light_prior.training_loss(model, low, features, result.rgb, target, objective, args)
    if result.color is not None and args.decision_weight:
        aux, valid = result.color.loss(target)
        loss = loss + args.decision_weight * aux
        record = torch.stack((aux.detach(), valid, aux.new_ones(()))) * low.size(0)
        bg_relation.accumulate(model.epoch_stats, {'teacher': record})
    loss.backward()
    return loss.detach()


def after_epoch(model, args, epoch):
    record = bg_light_prior.after_epoch(model, args, epoch)
    for key, names in [('direction', FIELDS[model.group]),
                       ('teacher', ('decision_loss', 'decision_valid'))]:
        totals = model.epoch_stats.pop(key, None)
        if totals is not None:
            *values, count = totals.tolist()
            record.update({name: value / count for name, value in zip(names, values)})
    return record


def options(parser):
    shared.options(parser, GROUPS)
    parser.add_argument('--decision-weight', type=float, default=.01,
                        help='Decision only: train-time action cross entropy. Zero skips the teacher.')
    parser.add_argument('--readout', choices=('model', 'original', 'fixed075'), default='model',
                        help='At evaluation, replace the active readout by the original or 75%% control.')


def setup_run(model, args, config, validation):
    if not math.isfinite(args.decision_weight) or args.decision_weight < 0:
        raise ValueError('--decision-weight must be finite and nonnegative')
    if args.command == 'train' and args.readout != 'model':
        raise ValueError('--readout original/fixed075 is for evaluation only')
    shared.setup_run(model, args, config, validation)
    model.readout = args.readout
    model.supervise_actions = args.command == 'train' and args.decision_weight > 0
    if model.group == 'decision' and args.command == 'train':
        print(f'Action supervision weight: {args.decision_weight}', flush=True)


if __name__ == '__main__':
    runner.main(VARIANT, HueDirectionCIDNet, backward, options, model_keys=('group',),
                resume_keys=('prior_weight', 'decision_weight'),
                setup_run=setup_run, after_epoch=after_epoch)
