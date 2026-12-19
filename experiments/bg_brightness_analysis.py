"""Measure where a trained BG brightness coordinate changes restoration."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments import ay, bg_brightness
from experiments.runner import Pairs, load_model, padded_input


def image_array(tensor):
    return tensor[0].permute(1, 2, 0).cpu().numpy()


def region_masks(low):
    hue, saturation, _ = cv2.split(cv2.cvtColor(low, cv2.COLOR_RGB2HSV))
    chromatic = saturation >= 0.2
    return saturation, {
        'all': np.ones_like(chromatic),
        'saturation_0_0.2': ~chromatic,
        'saturation_0.2_0.6': chromatic & (saturation < 0.6),
        'saturation_0.6_1': saturation >= 0.6,
        'red': chromatic & ((hue < 30) | (hue >= 330)),
        'green': chromatic & (hue >= 90) & (hue < 150),
        'blue': chromatic & (hue >= 210) & (hue < 270),
    }


def region_errors(totals, masks, pred, target, luma_error, coordinate_shift):
    delta_e = np.linalg.norm(cv2.cvtColor(pred, cv2.COLOR_RGB2Lab)
                             - cv2.cvtColor(target, cv2.COLOR_RGB2Lab), axis=2)
    dx, dy = (np.abs(np.diff(luma_error, axis=axis)) for axis in (1, 0))
    for name, mask in masks.items():
        horizontal = mask[:, :-1] & mask[:, 1:]
        vertical = mask[:-1, :] & mask[1:, :]
        totals[name] += (mask.sum(), np.abs(luma_error[mask]).sum(), delta_e[mask].sum(),
                         coordinate_shift[mask].sum(), horizontal.sum() + vertical.sum(),
                         dx[horizontal].sum() + dy[vertical].sum())


def correlation(values, other):
    if len(values) < 2 or np.ptp(values) == 0 or np.ptp(other) == 0:
        return None
    return float(np.corrcoef(values, other)[0, 1])


@torch.inference_mode()
def analyze(model, pairs, args):
    model.eval()
    model.trans.gated = args.eval_protocol == 'lolv1'
    model.trans.gated2 = args.eval_protocol == 'lolv2-real'
    model.trans.alpha = 0.8 if model.trans.gated2 else 1.
    shuffled, sources = (bg_brightness.shuffled_betas(model, pairs, args.device, args.seed)
                         if args.shuffle_beta else (None, None))
    totals, rows, lca_response = {}, [], {}

    def capture(name):
        def hook(_module, inputs, output):
            query_rms = inputs[0].square().mean().sqrt()
            residual_rms = output.square().mean().sqrt()
            lca_response[name] = (residual_rms / query_rms.clamp_min(1e-8)).item()
        return hook

    with ExitStack() as hooks:
        for stream, module in (('I_to_HV', model.HV_LCA2), ('HV_to_I', model.I_LCA2)):
            hooks.callback(module.ffn.register_forward_hook(capture(stream)).remove)
        for index, (low, target) in enumerate(DataLoader(pairs, batch_size=1)):
            low, target = low.to(args.device), target.to(args.device)
            height, width = low.shape[-2:]
            padded = padded_input(low)
            predicted_beta = model.beta(ay.thumbnail(padded))
            beta = shuffled[index:index + 1] if shuffled is not None else predicted_beta
            output = model.forward_with_beta(padded, beta)[..., :height, :width]
            if args.gt_mean:
                pred8 = image_array(output.mul(255).byte())
                target8 = image_array(target.mul(255).round().byte())
                pred_mean = cv2.cvtColor(pred8, cv2.COLOR_RGB2GRAY).mean()
                target_mean = cv2.cvtColor(target8, cv2.COLOR_RGB2GRAY).mean()
                gain = target_mean / pred_mean if pred_mean > 0 else 1.
                output = torch.as_tensor(np.clip(pred8 * gain / 255, 0, 1),
                                         dtype=low.dtype, device=low.device).permute(2, 0, 1)[None]
            saturation, masks = region_masks(image_array(low))
            error = (ay.luma(output) - ay.luma(target))[0, 0].cpu().numpy()
            shift = (low.amax(1, keepdim=True) - model.target_intensity(low, beta))[0, 0].cpu().numpy()
            if not totals:
                totals = {name: np.zeros(6, dtype=np.float64) for name in masks}
            region_errors(totals, masks, image_array(output), image_array(target), error, shift)
            rows.append({'image': pairs.pairs[index][0].name,
                         'beta_predicted': predicted_beta.item(), 'beta_used': beta.item(),
                         'beta_source': pairs.pairs[sources[index]][0].name if sources is not None else None,
                         'mean_input_luma': ay.luma(low).mean().item(),
                         'mean_input_saturation': float(saturation.mean()), 'lca_relative_rms': dict(lca_response)})

    regions = {}
    for name, (pixels, luma, delta_e, shift, edges, gradient) in totals.items():
        regions[name] = {'pixels': int(pixels), 'luma_mae': luma / pixels if pixels else None,
                         'delta_e76': delta_e / pixels if pixels else None,
                         'mean_peak_minus_input_coordinate': shift / pixels if pixels else None,
                         'gradient_edges': int(edges), 'luma_gradient_mae': gradient / edges if edges else None}
    beta_values = [row['beta_predicted'] for row in rows]
    return {'regions': regions, 'images': rows, 'beta': {
        'mean': float(np.mean(beta_values)), 'std': float(np.std(beta_values)),
        'pearson_input_luma': correlation(beta_values, [row['mean_input_luma'] for row in rows]),
        'pearson_input_saturation': correlation(beta_values, [row['mean_input_saturation'] for row in rows]),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--val-dir', required=True, type=Path, help='Paired data directory')
    parser.add_argument('--out', required=True, type=Path, help='Output JSON path')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval-protocol', choices=('plain', 'lolv1', 'lolv2-real'), default='plain')
    parser.add_argument('--gt-mean', action='store_true')
    parser.add_argument('--shuffle-beta', action='store_true')
    parser.add_argument('--seed', type=int, default=42, help='Beta permutation seed')
    args = parser.parse_args()
    model = bg_brightness.BrightnessCIDNet().to(args.device)
    checkpoint = load_model(args.checkpoint, model, bg_brightness.VARIANT)
    config = checkpoint['config']
    bg_brightness.configure(model, config)
    report = analyze(model, Pairs(args.val_dir), args)
    report.update(checkpoint=str(args.checkpoint), data=str(args.val_dir), epoch=checkpoint['epoch'],
                  interpolation=config['interpolation'], intensity_order=config['intensity_order'],
                  beta_mode=model.beta_mode, eval_protocol=args.eval_protocol, gt_mean=args.gt_mean,
                  shuffle_beta=args.shuffle_beta, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
