"""Compare the two learned local corrections on the same frozen BG Local proposal."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments import (
    bg_beta,
    bg_local,
    bg_local_direction,
    bg_local_dynamic,
    bg_local_gamma,
    bg_local_geometry,
    bg_local_response,
    bg_local_rms,
    bg_local_structure,
)
from experiments.runner import Pairs, padded_input


def edge_mae(prediction, reference, inside):
    # Even starting indices are within a 2x2 cell. Odd ones cross into the next cell.
    error = prediction - reference
    start = 0 if inside else 1
    dx = error.diff(dim=-1)[..., start::2]
    dy = error.diff(dim=-2)[..., start::2, :]
    return float(255 * (dx.abs().sum() + dy.abs().sum()) / (dx.numel() + dy.numel()))


@torch.inference_mode()
def analyze_image(model, low, target, *, check_gate=False):
    h, w = low.shape[-2:]
    if min(h, w) < 8:
        raise ValueError('Use images at least 8x8 for the boundary comparison')
    hvi, stem, beta, rgb, *color_params = model.input_features(padded_input(low))
    geometry = isinstance(model, bg_local_geometry.GeometryLocalCIDNet)
    dynamic = isinstance(model, bg_local_dynamic.DynamicLocalCIDNet)
    direction = isinstance(model, bg_local_direction.DirectionLocalCIDNet)
    if direction:
        inputs = (hvi, stem, beta, rgb, *color_params)
        est, stages = model.estimate_with_stages(*inputs)
    elif geometry:
        est, guide, gate = model.estimate_with_guide(hvi, stem, beta, rgb)
    elif dynamic:
        context = color_params.pop()
        est = model.estimate(hvi, stem, beta, rgb, context)
    else:
        est = model.estimate(hvi, stem, beta, rgb)
    light, color = model.local_basis(rgb, hvi[:, 2:])
    a = bg_local.expand_blocks(est.a) * light
    b = bg_local.expand_blocks(est.b) * color
    prior = est.prior.clamp_min(bg_local.FLOOR)
    height, width = h // 2, w // 2
    values = beta[..., :h, :w]
    row = {'beta': values.mean().item(), 'a_abs': est.a[..., :height, :width].abs().mean().item(),
           'b_abs': est.b[..., :height, :width].abs().mean().item(),
           'floor_fraction': (est.prior[..., :h, :w] < bg_local.FLOOR).float().mean().item()}
    if isinstance(model, bg_beta.BetaCIDNet):
        row.update(beta_spatial_std=values.std(unbiased=False).item(), beta_min=values.min().item(),
                   beta_max=values.max().item())
    if direction:
        weights = color_params[0]
        pred, scale, raw = model.reconstruction(est.state, beta, weights)
        pred = pred[..., :h, :w]
        row['axis_floor_fraction'] = (scale[..., :h, :w] < bg_local_direction.MIN_SCALE).float().mean().item()
        row['clip_fraction'] = (raw[..., :h, :w] > 1.).float().mean().item()
        row['readout_loss'] = bg_local_direction.readout_loss(stages, padded_input(target)).item()
        for level, stage in enumerate(stages, 1):
            row[f'lca{level}_abs_drift'] = stage.drift.abs().mean().item()
            row[f'lca{level}_gate_mean'] = stage.gate.mean().item()
            row[f'lca{level}_gate_std'] = stage.gate.std(unbiased=False).item()
        if check_gate:
            for mode in ('off', 'constant', 'shuffle'):
                changed, _ = model.estimate_with_stages(*inputs, drift_mode=mode)
                alt = model.decode_color(changed.state, beta, weights)[..., :h, :w]
                row[f'gate_{mode}_rgb_mae'] = float(255 * (alt - target).abs().mean())
                row[f'gate_{mode}_output_change'] = float(255 * (alt - pred).abs().mean())
    elif color_params:
        row['gamma'] = color_params[0].item()
    if dynamic:
        for channels, gain in model.modulation_gains(beta, context).items():
            row[f'gain_{channels}_abs'] = gain.abs().mean().item()
    if isinstance(model, bg_local_structure.StructureLocalCIDNet):
        if not geometry:
            guide = model.guidance(rgb, hvi, beta)
        row.update(local_beta=guide.beta.mean().item(), local_beta_std=guide.beta.std(unbiased=False).item(),
                   local_delta_abs=(guide.beta - beta.flatten(1).unsqueeze(2)).abs().mean().item(),
                   parallel_rms=guide.parallel.square().mean().sqrt().item(),
                   residual_rms=guide.residual.square().mean().sqrt().item())
    if geometry:
        mean, peak, fraction = bg_local_geometry.gate_stats(gate)
        row.update(gate_mean=mean.item(), gate_peak=peak.item(), active_fraction=fraction.item())
        if check_gate:
            # Intervene only on spatial routing. Keep both chroma parts and all weights fixed.
            shifted = torch.roll(gate, shifts=(gate.size(2) // 2, gate.size(3) // 2), dims=(2, 3))
            original = model.decode_color(est.state, beta)[..., :h, :w]
            for key, alt in [('zero', torch.zeros_like(gate)), ('shift', shifted)]:
                changed = model.estimate_for_gate(hvi, stem, beta, rgb, guide, alt)
                image = model.decode_color(changed.state, beta)[..., :h, :w]
                row[f'gate_{key}_rgb_mae'] = float(255 * (image - target).abs().mean())
                row[f'gate_{key}_output_change'] = float(255 * (image - original).abs().mean())
    if isinstance(model, bg_local_response.ResponseLocalCIDNet) and model.response_mode != 'off':
        stats, weight = model.guidance(hvi, rgb)
        row.update(contrast=stats.contrast.mean().item(), sensitivity=stats.sensitivity.mean().item(),
                   covariance=stats.covariance.mean().item(), response_weight=weight.mean().item(),
                   response_std=weight.std(unbiased=False).item())
    for key, output_i in (('off', prior), ('a', bg_local.redistribute(prior, a)),
                          ('b', bg_local.redistribute(prior, b)), ('model', est.state[:, 2:])):
        state = torch.cat((est.state[:, :2], output_i), 1)
        output = model.decode_color(state, beta, *color_params)[..., :h, :w]
        pred, gt = output.amax(1), target.amax(1)
        row[key + '_rgb_mae'] = float(255 * (output - target).abs().mean())
        row[key + '_within_mae'] = edge_mae(pred, gt, True)
        row[key + '_across_mae'] = edge_mae(pred, gt, False)
    drift = F.avg_pool2d(est.state[:, 2:] - prior, 2)
    row['max_mean_drift'] = drift[..., :height, :width].abs().max().item()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--eval-protocol', choices=('plain', 'lolv1', 'lolv2-real'), default='plain')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--check-gate', action='store_true',
                        help='Intervene on Geometry LCA2 or Direction E6 gates using the same weights')
    args = parser.parse_args()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    models = {bg_beta.VARIANT: (bg_beta.BetaCIDNet, bg_beta.configure),
              bg_local_direction.VARIANT: (bg_local_direction.DirectionLocalCIDNet, bg_local_direction.configure),
              bg_local_dynamic.VARIANT: (bg_local_dynamic.DynamicLocalCIDNet, bg_local_dynamic.configure),
              bg_local_rms.VARIANT: (bg_local_rms.RMSLocalCIDNet, bg_local_rms.configure),
              bg_local_geometry.VARIANT: (bg_local_geometry.GeometryLocalCIDNet, bg_local_geometry.configure),
              bg_local.VARIANT: (bg_local.LocalCIDNet, bg_local.configure),
              bg_local_gamma.VARIANT: (bg_local_gamma.GammaLocalCIDNet, bg_local.configure),
              bg_local_response.VARIANT: (bg_local_response.ResponseLocalCIDNet, bg_local_response.configure),
              bg_local_structure.VARIANT: (bg_local_structure.StructureLocalCIDNet, bg_local_structure.configure)}
    if ckpt['variant'] not in models:
        parser.error(f"Expected a BG Local checkpoint, found {ckpt['variant']}")
    direction_e6 = ckpt['variant'] == bg_local_direction.VARIANT and ckpt['config']['scheme'] == 'e6'
    if args.check_gate and ckpt['variant'] != bg_local_geometry.VARIANT and not direction_e6:
        parser.error('--check-gate requires BG Local Geometry or Direction E6')
    model_class, configure = models[ckpt['variant']]
    model = model_class().to(args.device).eval()
    model.load_state_dict(ckpt['model'])
    configure(model, ckpt['config'])
    model.trans.gated = args.eval_protocol == 'lolv1'
    model.trans.gated2 = args.eval_protocol == 'lolv2-real'
    model.trans.alpha = 0.8 if model.trans.gated2 else 1.
    pairs = Pairs(args.val_dir)
    rows = {}
    for index, (low, target) in enumerate(DataLoader(pairs, batch_size=1)):
        rows[pairs.pairs[index][0].name] = analyze_image(
            model, low.to(args.device), target.to(args.device), check_gate=args.check_gate)
    means = {k: sum(row[k] for row in rows.values()) / len(rows) for k in next(iter(rows.values()))}
    report = {
        'variant': ckpt['variant'], 'checkpoint': str(args.checkpoint), 'epoch': ckpt['epoch'],
        'data': str(args.val_dir), 'local_mode': model.local_mode, 'b_source': model.b_source,
        'orthogonal': model.orthogonal, 'protocol': args.eval_protocol, 'mean': means, 'images': rows,
    }
    if isinstance(model, (bg_beta.BetaCIDNet, bg_local_geometry.GeometryLocalCIDNet)):
        report['scheme'] = model.scheme
    if isinstance(model, bg_local_direction.DirectionLocalCIDNet):
        report.update(scheme=model.scheme, anchor_window=model.anchor_window, drift_mode=model.drift_mode)
    if isinstance(model, bg_local_dynamic.DynamicLocalCIDNet):
        report.update(equal_weights=model.equal_weights, condition_mode=model.condition_mode,
                      modulation_strength=model.modulation_strength)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(means))


if __name__ == '__main__':
    main()
