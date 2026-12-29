"""Shared V4 correction boundary and checkpoint handling for full training."""
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.af_backbone import resize
from experiments.bg_coarse_fine import expand_blocks
from experiments.bg_dual_structure import DualStructureCIDNet, VARIANT as V4
from experiments.bg_texture import remove_block_mean


class V4Extension(DualStructureCIDNet):
    def coarse_state(self, draft):
        # Mirror i2_no_obs -> i2_additive. Keep both original heads' observation
        # slots zero and expose the pre-fine state without any mutable hooks.
        size = draft.shape[-2:]
        pooled = F.avg_pool2d(torch.cat((torch.zeros_like(draft), draft), 1), 2)
        dhv, di = self.coarse(pooled).split((2, 1), 1)
        di = di + self.coarse_guide(pooled)
        ic = draft[:, 2:] + (expand_blocks(di) + remove_block_mean(resize(di, size)))
        return torch.cat((draft[:, :2] + resize(dhv, size), ic), 1)

    def initialize(self, *, v4=None, no_obs=None):
        if (v4 is None) == (no_obs is None):
            raise ValueError('Choose one warm start')
        source = DualStructureCIDNet()
        if no_obs is not None:
            source.initialize_from_no_obs(no_obs)
        else:
            ck = torch.load(v4, map_location='cpu', weights_only=True)
            if ck.get('variant') != V4:
                raise ValueError('Expected a full bg_dual_structure checkpoint')
            source.load_state_dict(ck['model'], strict=True)
        state = source.state_dict()
        # Validate the source against V4 first. Fill only the extension's extra
        # keys from this fresh instance, keeping every V4 key mandatory.
        state.update({k: v for k, v in self.state_dict().items() if k not in state})
        self.load_state_dict(state, strict=True)

    def initialize_from_no_obs(self, path):
        self.initialize(no_obs=path)


def add_options(parser, groups):
    parser.add_argument('--group', choices=groups)
    warm = parser.add_mutually_exclusive_group()
    warm.add_argument('--init-v4', type=Path, help='Full bg_dual_structure checkpoint')
    warm.add_argument('--init-i2-no-obs', type=Path, help='Full bg_hue / i2_no_obs checkpoint')


def setup_run(model, args, config, validation):
    warm = args.init_v4 or args.init_i2_no_obs
    if args.init or (warm and (args.resume or args.command != 'train')):
        raise ValueError('Use one warm start only on a new train run')
    if args.command == 'train' and not any((args.l1_weight, args.edge_weight,
                                             args.ssim_weight, args.perceptual_weight)):
        raise ValueError('Enable a reconstruction loss')
    if warm:
        model.initialize(v4=args.init_v4, no_obs=args.init_i2_no_obs)
        print(f'Initialized from {warm}')
