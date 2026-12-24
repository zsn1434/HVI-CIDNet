"""Measure beta and I_LCA2 interventions on Train only, with a frozen Response teacher."""
import argparse
from pathlib import Path

import torch

from experiments import bg_local_response as response
from experiments import runner
from experiments.memory_retrieval import BETAS, GRID, descriptor, patches
from experiments.response_bank import (FORMAT, KeyEncoder, check_response, file_hash, fingerprints,
                                       scene_groups, thumbnail)


def predict(model, rgb, beta, scale=None):
    hvi = model.encode_color(rgb, beta)
    stem = model.encode_intensity_input(rgb, hvi[:, 2:])
    estimate = model.estimate(hvi, stem, beta, rgb, message_scale=scale)
    return model.decode_color(estimate.state, beta)


@torch.inference_mode()
def measure(model, encoder, low, gt, alpha):
    """Global scores use native pixels. Local gains use overlapping windows on a whole thumbnail."""
    h, w = low.shape[-2:]
    full = runner.padded_input(low)
    small = thumbnail(low)
    target = thumbnail(gt)
    scores, keys, gains = [], [], []
    for anchor in BETAS:
        beta = low.new_full((1, 1, 1, 1), anchor)
        pred = (alpha * predict(model, full, beta)[..., :h, :w]).clamp(0., 1.)
        scores.append(-10 * (pred - gt).square().mean().clamp_min(1.e-10).log10())
        if encoder is None:
            continue
        keys.append(encoder(small, beta)[0])
        if getattr(model, 'probe_sites', ()):
            gains.append(model.measure_sites(small, target, beta, alpha))
            continue
        errors = []
        for scale in (.9, 1.1):
            pred = (alpha * predict(model, small, beta, scale)).clamp(0., 1.)
            errors.append(patches((pred - target).square().mean(1, keepdim=True))[0, :, 0])
        gains.append(10 * ((errors[0] + 1.e-10) / (errors[1] + 1.e-10)).log10())
    row = dict(keys=descriptor(small)[0], scores=torch.stack(scores))
    if encoder is not None:
        row.update(local_keys=torch.stack(keys).half(), gains=torch.stack(gains))
    return row


def collect(model, pairs, hashes, groups, protocol, alpha, *, local):
    """Run identical train-only interventions offline and during an online refresh.

    predict() explicitly sets beta and bypasses existing retrieval. The student's
    training mode, evaluation gates and gradient settings must survive a refresh.
    """
    training = model.training
    saved = model.trans.gated, model.trans.gated2, model.trans.alpha
    try:
        model.eval()
        model.trans.gated = protocol == 'lolv1'
        model.trans.gated2 = protocol == 'lolv2-real'
        model.trans.alpha = .8 if model.trans.gated2 else 1.
        return _collect(model, pairs, hashes, groups, protocol, alpha, local)
    finally:
        model.trans.gated, model.trans.gated2, model.trans.alpha = saved
        model.train(training)


def _collect(model, pairs, hashes, groups, protocol, alpha, local):
    device = next(model.parameters()).device
    n = len(pairs)
    if len(groups.unique()) < 2:
        raise ValueError('Need at least two distinct scene groups for leave-one-group-out retrieval')
    data = dict(format=FORMAT, betas=BETAS, eval_protocol=protocol, alpha=alpha, hashes=hashes, groups=groups,
                keys=torch.empty(n, 52), scores=torch.empty(n, len(BETAS)))
    encoder = None
    if local:
        encoder = KeyEncoder(model)
        cells = GRID[0] * GRID[1]
        data.update(encoder={k: v.cpu() for k, v in encoder.state_dict().items()},
                    local_keys=torch.empty(n, len(BETAS), cells, 144, dtype=torch.float16),
                    gains=torch.empty(n, len(BETAS), cells))
        if getattr(model, 'probe_sites', ()):
            data['sites'] = model.probe_sites
            data['gains'] = torch.empty(n, len(BETAS), cells, len(model.probe_sites))
    print(f'Train pairs={n}, groups={len(groups.unique())}, protocol={protocol}, '
          f'local={encoder is not None}', flush=True)
    for i, (low, gt) in enumerate(pairs):
        row = measure(model, encoder, low[None].to(device), gt[None].to(device), alpha)
        for key, value in row.items():
            data[key][i].copy_(value)
            if not torch.isfinite(data[key][i]).all():
                raise ValueError(f'Non-finite {key} for {pairs.pairs[i][0]}')
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == n:
            print(f'Processed {i + 1}/{n}', flush=True)
    return data


def build(args):
    if args.output.exists():
        raise FileExistsError(f'Choose a new filename for the bank: {args.output}')
    pairs = runner.Pairs(args.train_dir)
    model = response.ResponseLocalCIDNet()
    checkpoint = runner.load_model(args.checkpoint, model, response.VARIANT)
    config = checkpoint['config']
    response.configure(model, config)
    check_response(model)
    del checkpoint
    model.to(args.device).requires_grad_(False).eval()
    protocol = config.get('eval_protocol', 'plain')
    alpha = config.get('alpha', 1.)
    hashes = fingerprints(pairs.pairs)
    groups = scene_groups(pairs.pairs, hashes, args.scene_map)
    data = collect(model, pairs, hashes, groups, protocol, alpha, local=not args.global_only)
    data['teacher_sha256'] = file_hash(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner.save_checkpoint(data, args.output)
    print(f'Saved {args.output} SHA-256={file_hash(args.output)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dir', required=True, type=Path, help='Paired training data only')
    parser.add_argument('--checkpoint', required=True, type=Path, help='Frozen bg_local_response best.pt')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--global-only', action='store_true', help='Skip all local features and probes')
    parser.add_argument('--scene-map', type=Path, help='Optional CSV with low,scene for each low filename')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    build(parser.parse_args())


if __name__ == '__main__':
    main()
