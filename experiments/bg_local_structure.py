"""BG Local with cross-exposure structure supervision and chroma projections in LCA2."""
import math
from functools import partial

import torch
from torch import nn

from experiments import ay, bg_brightness, bg_local
from experiments.runner import main
from experiments.structure_axis import StructureAxis, alignment_loss

VARIANT = 'bg_local_structure'
AXIS_KEYS = ('structure_axis', 'structure_temperature', 'structure_target', 'structure_weight')
RESUME_KEYS = (*bg_local.RESUME_KEYS, *AXIS_KEYS, 'projection_mode', 'structure_branch')


class StructureLocalCIDNet(bg_local.LocalCIDNet):
    def __init__(self):
        super().__init__()
        self.axis = StructureAxis()
        channels = self.I_LCA2.ffn.q.in_channels
        self.query_shift = nn.Conv2d(4, channels, 1, bias=False)
        self.kv_shift = nn.Conv2d(4, channels, 1, bias=False)
        nn.init.zeros_(self.query_shift.weight)
        nn.init.zeros_(self.kv_shift.weight)
        self.structure_axis = 'local'
        self.structure_temperature = .2
        self.projection_mode = 'split'
        self.structure_branch = 'both'

    def guidance(self, rgb, hvi, beta):
        return self.axis(rgb, hvi, self.radius(hvi[:, 2:]), beta, self.intensity_order,
                         adaptive=self.structure_axis == 'local' and self.beta_mode != 'fixed',
                         temperature=self.structure_temperature, shuffle=self.projection_mode == 'shuffle')

    def exchange_structure(self, hv, light, hvi, *, guide):
        aligned, residual = guide.parallel, guide.residual
        if self.projection_mode == 'tied':
            # Equal contributions of the two components. Retain the same adapter shapes.
            aligned = residual = (aligned + residual) * .5
        parts = torch.cat((aligned, residual), dim=1)
        block = self.HV_LCA2
        if self.structure_branch == 'i':
            color_skip = block(hv, light)
        else:
            # Alter only the chroma-side query to the I -> HV message.
            query = block.norm(hv + self.query_shift(parts))
            updated = hv + block.ffn(query, block.norm(light))
            color_skip = block.gdfn(block.norm(updated))
        source = hv if self.structure_branch == 'hv' else hv + self.kv_shift(parts)
        return hv, light, color_skip, self.I_LCA2(light, source)

    def estimate_with_guide(self, hvi, stem, beta, rgb):
        guide = self.guidance(rgb, hvi, beta)
        exchange = None if self.projection_mode == 'off' else partial(self.exchange_structure, guide=guide)
        est = super().estimate(hvi, stem, beta, rgb, quarter_exchange=exchange)
        return est, guide

    def estimate(self, hvi, stem, beta, rgb):
        return self.estimate_with_guide(hvi, stem, beta, rgb)[0]


def backward(model, low, small, target, objective, args):
    hvi, stem, beta, rgb = model.input_features(low, small)
    est, guide = model.estimate_with_guide(hvi, stem, beta, rgb)
    loss = bg_local.local_loss(model, est, beta, target, objective, args)
    if args.structure_weight and model.beta_mode != 'fixed':
        loss = loss + args.structure_weight * alignment_loss(guide.direction, low, target, args.structure_target)
    loss.backward()
    return loss.detach()


def axis_options(parser):
    parser.add_argument('--structure-axis', choices=('local', 'global'), default='local')
    parser.add_argument('--structure-temperature', type=float, default=.2)
    parser.add_argument('--structure-target', choices=('max', 'luma'), default='max')
    parser.add_argument('--structure-weight', type=float, default=.05)


def options(parser):
    bg_local.local_options(parser)
    axis_options(parser)
    parser.add_argument('--projection-mode', choices=('split', 'tied', 'shuffle', 'off'), default='split')
    parser.add_argument('--structure-branch', choices=('both', 'i', 'hv'), default='both',
                        help='Receiver of the modified attention message')


def configure_axis(model, config):
    weight = config['structure_weight']
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('--structure-weight must be finite and nonnegative')
    temperature = config['structure_temperature']
    if not math.isfinite(temperature) or temperature < .02:
        raise ValueError('--structure-temperature must be finite and at least 0.02')
    model.structure_temperature = temperature
    model.structure_axis = config['structure_axis']


def configure(model, config):
    bg_local.configure(model, config)
    configure_axis(model, config)
    model.projection_mode = config['projection_mode']
    model.structure_branch = config['structure_branch']


if __name__ == '__main__':
    main(VARIANT, StructureLocalCIDNet, backward, options, configure=configure,
         resume_keys=RESUME_KEYS, train_dataset=ay.ContextCrops,
         evaluation_predictor=bg_brightness.evaluation_predictor,
         init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet))
