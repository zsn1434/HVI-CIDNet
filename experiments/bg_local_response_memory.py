"""BG Local Response with a frozen global bank and optional local I_LCA2 retrieval."""
import math
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments import aa, bg_local, bg_local_response as response, runner
from experiments.response_bank import (LOCAL_MODES, ExperienceBank, check_response, file_hash, load_bank,
                                       thumbnail)

VARIANT = 'bg_local_response_memory'
MEMORY_KEYS = ('memory_mode', 'memory_k', 'memory_temperature', 'memory_mix')
RESUME_KEYS = (*response.RESUME_KEYS, *MEMORY_KEYS, 'bank_sha256')


class MemoryCrops(aa.ContextCrops):
    def pack(self, low_crop, gt_crop, low, target, box):
        return low_crop, aa.thumbnail(low[None])[0], thumbnail(low[None])[0], box, gt_crop

    def __getitem__(self, index):
        *inputs, gt = super().__getitem__(index)
        return *inputs, torch.tensor(index), gt


def aligned_vote(vote, boxes, size):
    if boxes is None:
        vote = F.interpolate(vote, size=size, mode='bilinear', align_corners=False)
    else:
        vote = aa.sample_exposure(vote, boxes, size)
    return vote - vote.mean((-2, -1), keepdim=True)


class MemoryResponseCIDNet(response.ResponseLocalCIDNet):
    def __init__(self):
        super().__init__()
        self.memory_mode = 'off'
        self.memory_k = 8
        self.memory_temperature = .2
        self.memory_mix = 1.
        self.memory_strength = 1.
        self.bank = None
        self.gain = nn.Parameter(torch.zeros(()))
        self.local_strength = nn.Parameter(torch.zeros(()))
        self.totals = None

    def attach_bank(self, path, **kwargs):
        check_response(self)
        local = self.memory_mode in LOCAL_MODES
        data, digest = load_bank(path, local=local, **kwargs)
        self.bank = ExperienceBank(self, data, local=local).to(self.gain.device)
        return digest

    def condition(self, rgb, small=None, thumb=None, boxes=None, ids=None):
        base = self.beta(aa.thumbnail(rgb) if small is None else small)
        if self.memory_mode == 'off' or self.memory_strength == 0:
            return base, None
        if self.bank is None:
            raise RuntimeError('Load the training bank before using memory')
        if self.training and ids is None:
            raise ValueError('Train indices are required to exclude self and same-scene retrieval')
        if thumb is None:
            thumb = thumbnail(rgb)
        result = self.bank.retrieve(thumb, ids, self.memory_k, self.memory_temperature)
        mix = self.memory_mix * self.memory_strength * result.confidence
        beta = torch.lerp(base, result.beta, mix)
        scale = None
        if self.memory_mode == 'gain':
            scale = 1. + self.memory_strength * self.gain
        elif self.memory_mode in LOCAL_MODES:
            vote = self.bank.vote(thumb, beta.detach(), result)
            if self.memory_mode == 'shuffle':
                vote = torch.roll(vote, (vote.size(2) // 2, vote.size(3) // 2), (2, 3))
            scale = self.local_scales(rgb, vote, boxes)
        if self.training:
            with torch.no_grad():
                values = torch.stack([v.sum() for v in (base, result.beta, mix, beta, (beta - base).abs())])
                self.totals = values if self.totals is None else self.totals + values
        return beta, scale

    def local_scales(self, rgb, vote, boxes):
        size = (rgb.size(2) // 4, rgb.size(3) // 4)
        spatial = self.local_strength * aligned_vote(vote, boxes, size)
        return 1. + self.memory_strength * self.gain + self.memory_strength * spatial

    def modulation_stats(self):
        stats = {}
        if self.memory_mode != 'global':
            stats['message_gain'] = self.gain.item()
        if self.memory_mode in LOCAL_MODES:
            stats['local_strength'] = self.local_strength.item()
        return stats

    def restore(self, rgb, *context):
        beta, scale = self.condition(rgb, *context)
        hvi = self.encode_color(rgb, beta)
        stem = self.encode_intensity_input(rgb, hvi[:, 2:])
        est = self.estimate(hvi, stem, beta, rgb, message_scale=scale)
        return est, beta

    def forward(self, rgb):
        est, beta = self.restore(rgb)
        return self.decode_color(est.state, beta)


def backward(model, low, small, thumb, boxes, ids, target, objective, args):
    est, beta = model.restore(low, small, thumb, boxes, ids)
    loss = bg_local.local_loss(model, est, beta, target, objective, args)
    loss.backward()
    return loss.detach()


def after_epoch(model, args, epoch):
    if model.totals is None:
        return {}
    keys = ('beta_cnn', 'beta_bank', 'memory_weight', 'beta_fused', 'beta_abs_shift')
    stats = dict(zip(keys, (model.totals / len(model.bank.keys)).tolist()))
    model.totals = None
    stats.update(model.modulation_stats())
    return stats


def options(parser):
    response.options(parser)
    parser.add_argument('--bank', type=Path, help='Train-only bank built with experiments.build_response_bank')
    retrieval_options(parser)


def retrieval_options(parser, *, all_lca=False):
    choices = ('all-lca', 'lca2') if all_lca else ('off', 'global', 'gain', 'joint', 'shuffle')
    parser.add_argument('--memory-mode', choices=choices, default='all-lca' if all_lca else 'global',
                        help='Training ablation. Evaluation restores the mode from the checkpoint.')
    parser.add_argument('--memory-k', type=int, default=8)
    parser.add_argument('--memory-temperature', type=float, default=.2, help='Anchor softmax temperature in dB')
    parser.add_argument('--memory-mix', type=float, default=1., help='Upper bound on continuous memory weight')


def configure(model, config):
    response.configure(model, config)
    for key in MEMORY_KEYS:
        setattr(model, key, config[key])
    check_response(model)
    if model.memory_k < 1 or not math.isfinite(model.memory_temperature) or model.memory_temperature <= 0:
        raise ValueError('Use --memory-k >= 1 and a finite positive --memory-temperature')
    if not 0 <= model.memory_mix <= 1:
        raise ValueError('--memory-mix must be in [0, 1]')
    model.gain.requires_grad_(model.memory_mode in ('gain', 'joint', 'shuffle'))
    model.local_strength.requires_grad_(model.memory_mode in LOCAL_MODES)


def setup_run(model, args, config, validation):
    if args.shuffle_beta:
        raise ValueError('--shuffle-beta is unsupported here. Use --memory-mode shuffle for the spatial control.')
    if model.memory_mode == 'off':
        return
    path = args.bank or config.get('bank')
    if not path:
        raise ValueError('Provide --bank or train with --memory-mode off')
    train = runner.Pairs(args.train_dir) if args.command == 'train' else None
    args.bank = Path(path).resolve()
    args.bank_sha256 = model.attach_bank(args.bank, train=train, validation=validation,
                                         expected_hash=config.get('bank_sha256'))
    if args.command == 'train' and args.source_checkpoint:
        if file_hash(args.source_checkpoint) != model.bank.teacher_sha256:
            warnings.warn('The Response initialization and the teacher used to build this bank differ.')
    if model.bank.eval_protocol != args.eval_protocol:
        warnings.warn(f'Bank used {model.bank.eval_protocol}, current evaluation uses {args.eval_protocol}.')
    print(f'Loaded {len(model.bank.keys)} training records, mode={model.memory_mode}, '
          f'SHA-256={args.bank_sha256}', flush=True)


if __name__ == '__main__':
    runner.main(VARIANT, MemoryResponseCIDNet, backward, options, configure=configure,
                resume_keys=RESUME_KEYS, train_dataset=MemoryCrops, setup_run=setup_run,
                after_epoch=after_epoch, init_variant=(response.VARIANT, response.ResponseLocalCIDNet))
