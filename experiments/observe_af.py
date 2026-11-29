"""Paired RGB error analysis for the actual AF/AF-wide correction stages."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.af import ResidualCIDNet
from experiments.af_wide import WideResidualCIDNet
from experiments.runner import Pairs, padded_input
from measure import calculate_psnr, calculate_ssim
from net.CIDNet import CIDNet


def stages(model, rgb):
    values = {}

    def capture(key):
        def hook(module, inputs, output):
            values[key] = output
        return hook

    def before_fine(module, inputs):
        values['coarse'] = inputs[0][:, 3:]

    hvi, intensity = model.input_features(rgb)
    with ExitStack() as hooks:
        for block, name in ((model.HVD_block0, 'hv'), (model.ID_block0, 'i')):
            hooks.callback(block.register_forward_hook(capture(name)).remove)
        hooks.callback(model.fine.register_forward_pre_hook(before_fine).remove)
        final = model.enhance(hvi, intensity)
    trunk = torch.cat((values['hv'], values['i']), 1)
    return {'proposal': model.trans.PHVIT(hvi + trunk),
            'coarse': model.trans.PHVIT(hvi + values['coarse']), 'final': final}


def band_errors(error, size):
    h, w = error.shape[-2:]
    means = F.avg_pool2d(error, size, size, ceil_mode=True, count_include_pad=False)
    low = means.repeat_interleave(size, -2).repeat_interleave(size, -1)[..., :h, :w]
    return low.square().mean().item(), (error - low).square().mean().item()


def measurements(prediction, target, lpips_net):
    # Same quantization as runner.paired_metrics. Band energies use [0,1] units.
    pred = prediction[..., :target.size(-2), :target.size(-1)].clamp(0, 1).mul(255).byte()
    gt = target.mul(255).round().byte()
    pred_rgb, gt_rgb = (x[0].permute(1, 2, 0).cpu().numpy() for x in (pred, gt))
    error = (pred.float() - gt.float()) / 255
    row = dict(psnr=calculate_psnr(pred_rgb, gt_rgb), ssim=calculate_ssim(pred_rgb, gt_rgb),
               mse=error.square().mean().item(),
               global_bias=error.mean(dim=(-2, -1)).square().mean().item())
    h, w = error.shape[-2:]
    for size in (2, 8, 16):
        row[f'low{size}'], row[f'high{size}'] = band_errors(error, size)
        row[f'region{size}'] = row[f'low{size}'] - row['global_bias']
        # Exact expected between-block energy after uniformly permuting RGB error vectors.
        blocks = ((h + size - 1) // size) * ((w + size - 1) // size)
        row[f'permuted_region{size}'] = (row['mse'] - row['global_bias']) * (blocks - 1) / max(h * w - 1, 1)
    if lpips_net is not None:
        row['lpips'] = lpips_net(pred.float() / 127.5 - 1, gt.float() / 127.5 - 1).item()
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Runner AF or AF-wide checkpoint')
    parser.add_argument('--baseline', type=Path, help='Independent runner baseline checkpoint or CIDNet state_dict')
    parser.add_argument('--val-dir', type=Path, required=True)
    parser.add_argument('--protocol', choices=('lolv2-real', 'plain'), required=True)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--lpips', action='store_true')
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model = {'af': ResidualCIDNet, 'af_wide': WideResidualCIDNet}[checkpoint['variant']]()
    model.load_state_dict(checkpoint['model'])
    model.use_input = not checkpoint['config']['residual_only']
    baseline = None
    if args.baseline:
        state = torch.load(args.baseline, map_location='cpu')
        if 'variant' in state and state['variant'] != 'baseline':
            parser.error('--baseline requires a baseline checkpoint')
        baseline = CIDNet()
        baseline.load_state_dict(state.get('model', state))
    for network in (model, baseline):
        if network is not None:
            network.to(args.device).eval()
            network.trans.gated2 = args.protocol == 'lolv2-real'
            network.trans.alpha = 0.8 if network.trans.gated2 else 1.0
    lpips_net = None
    if args.lpips:
        import lpips
        lpips_net = lpips.LPIPS(net='alex').to(args.device).eval()
    data = Pairs(args.val_dir)
    rows = []
    for index, (low_path, _) in enumerate(data.pairs):
        low, target = data[index]
        low = padded_input(low[None].to(args.device))
        target = target[None].to(args.device)
        outputs = stages(model, low)
        if baseline is not None:
            outputs['baseline'] = baseline(low)
        for stage, output in outputs.items():
            rows.append(dict(image=low_path.name, stage=stage, **measurements(output, target, lpips_net)))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for stage in dict.fromkeys(row['stage'] for row in rows):
        group = [row for row in rows if row['stage'] == stage]
        print(stage, {k: float(np.mean([row[k] for row in group])) for k in group[0]
                      if k not in ('image', 'stage')})


if __name__ == '__main__':
    main()
