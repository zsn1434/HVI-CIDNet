"""Measure validation PSNR for fixed steps and a GT-assisted blockwise step oracle."""
import argparse
import json
from pathlib import Path

import torch

from experiments.af_wide import WideResidualCIDNet
from experiments.az import STEPS, StepCIDNet, block_mean, expand_blocks
from experiments.runner import Pairs, load_model, padded_input


def psnr(mse):
    return 10 * torch.log10(255 ** 2 / (mse + 1e-8))


def scores(errors, block):
    shape = errors.shape[-2:]
    choice = block_mean(errors, block).argmin(1, keepdim=True)
    chosen = errors.gather(1, expand_blocks(choice, block, shape))
    return psnr(errors.mean(dim=(-2, -1)))[0], psnr(chosen.mean())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--val-dir', type=Path, required=True)
    parser.add_argument('--eval-protocol', choices=('plain', 'lolv2-real'), default='lolv2-real')
    parser.add_argument('--block', type=int, default=16)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.block <= 0:
        parser.error('block must be positive')
    base = WideResidualCIDNet()
    ckpt = load_model(args.checkpoint, base, 'af_wide')
    model = StepCIDNet()
    model.load_state_dict(base.state_dict(), strict=False)
    model.use_input = not ckpt['config'].get('residual_only', False)
    model.to(args.device).eval()
    pairs = Pairs(args.val_dir)
    fixed, oracle = [], []
    for low, target in pairs:
        image = padded_input(low[None].to(args.device))
        parts = model.components(*model.input_features(image))
        errors = model.candidate_errors(*parts, target[None].to(args.device), args.eval_protocol)
        per_step, per_block = scores(errors, args.block)
        fixed.append(per_step)
        oracle.append(per_block)
    means = torch.stack(fixed).mean(0)
    bound = torch.stack(oracle).mean().item()
    print(json.dumps({
        'images': len(pairs), 'block': args.block, 'protocol': args.eval_protocol,
        'fixed_psnr': dict(zip(STEPS, means.tolist())), 'best_global_step': STEPS[means.argmax().item()],
        'oracle_psnr': bound, 'gain_over_best_global': bound - means.max().item(),
    }))


if __name__ == '__main__':
    main()
