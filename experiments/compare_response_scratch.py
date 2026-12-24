"""Compare validation trajectories at shared epochs for matched Response runs."""
import argparse
import json
from pathlib import Path
from statistics import mean


MATCH = ('seed', 'eval_protocol', 'alpha', 'gt_mean', 'train_dir', 'val_dir', 'crop',
         'batch_size', 'epochs', 'lr', 'l1_weight', 'ssim_weight', 'edge_weight',
         'hvi_weight', 'perceptual_weight', 'init', 'source_checkpoint')


def compare(paths, first=1, tail=5):
    configs, logs = [], []
    for path in paths:
        configs.append(json.loads((path / 'config.json').read_text()))
        rows = [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines()]
        logs.append({r['epoch']: r for r in rows if 'psnr' in r and r['epoch'] >= first})
    for key in MATCH:
        if len({c.get(key) for c in configs}) != 1:
            raise ValueError(f'Mismatched {key}. Compare runs with the same training and evaluation setup.')
    if len({c['train_fingerprint'] for c in configs if 'train_fingerprint' in c}) > 1:
        raise ValueError('Training images or scene assignments differ')
    epochs = sorted(set.intersection(*(set(log) for log in logs)))
    if not epochs:
        raise ValueError('No shared validation epochs in the selected range')
    recent = epochs[-tail:]
    print(f'Validation epochs {epochs[0]}..{epochs[-1]} (shared={len(epochs)}, tail={len(recent)})')
    print('run\tbest_ep\tPSNR\tSSIM\tLPIPS\ttail_PSNR\tvs_first\tlast_refresh')
    baseline = mean(logs[0][e]['psnr'] for e in recent)
    for path, log in zip(paths, logs):
        best = max((log[e] for e in epochs), key=lambda r: r['psnr'])
        score = mean(log[e]['psnr'] for e in recent)
        lpips = f"{best['lpips']:.4f}" if 'lpips' in best else '-'
        print(f"{path.parent.name}/{path.name}\t{best['epoch']}\t{best['psnr']:.4f}\t"
              f"{best['ssim']:.4f}\t{lpips}\t{score:.4f}\t{score - baseline:+.4f}\t"
              f"{log[epochs[-1]].get('last_refresh', '-')}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--from-epoch', type=int, default=1)
    parser.add_argument('--tail', type=int, default=5)
    args = parser.parse_args()
    if len(args.runs) < 2 or args.tail < 1:
        parser.error('Provide at least two run directories and a positive --tail')
    compare(args.runs, args.from_epoch, args.tail)
