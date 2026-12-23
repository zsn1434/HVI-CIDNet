"""Run a matched set of BG beta experiments. Put extra runner options after --."""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMES = ('pixel', 'gray', 'context', 'hybrid', 'multi')
PROTOCOL = {'real': 'lolv2-real', 'v1': 'lolv1', 'syn': 'plain'}
PRESETS = {
    'real': ['--crop', '0', '--batch-size', '1', '--epochs', '1500',
             '--l1-weight', '0', '--ssim-weight', '0', '--edge-weight', '0'],
    'v1': ['--crop', '256', '--batch-size', '8', '--epochs', '1500'],
    'syn': ['--crop', '0', '--batch-size', '1', '--epochs', '500'],
}
# The original bg_local module doesn't accept experiment-specific options.
SHARED_FLAGS = {
    '--epochs', '--batch-size', '--crop', '--lr', '--workers', '--eval-every', '--device', '--lpips', '--init',
    '--l1-weight', '--ssim-weight', '--edge-weight', '--hvi-weight', '--perceptual-weight',
    '--alpha', '--gt-mean', '--eval-protocol', '--interpolation', '--intensity-order', '--beta-mode',
    '--fixed-beta', '--local-mode', '--b-source', '--no-orthogonalization', '--coarse-loss-weight',
    '--fine-gradient-weight', '--region-mean-weight', '--preclamp-i-weight',
}


def extra_options(extra, baseline, resume):
    result = []
    keep = True
    for arg in extra:
        if arg.startswith('--'):
            key = arg.split('=')[0]
            keep = (not baseline or key in SHARED_FLAGS) and not (resume and key.startswith('--init'))
        if keep:
            result.append(arg)
    return result


def split_dirs(args, root):
    data = args.data
    v1 = args.dataset == 'v1'
    train = Path(os.getenv('BG_TRAIN') or data / ('our485' if v1 and (data / 'our485').is_dir() else 'Train'))
    val = Path(os.getenv('BG_VAL') or data / 'Val')
    test = Path(os.getenv('BG_TEST') or data / ('eval15' if v1 and (data / 'eval15').is_dir() else 'Test'))
    if args.holdout:
        split = root / 'split'
        if train.resolve() == test.resolve():
            raise ValueError('Cannot take a holdout from Test')
        if args.dry_run:
            train, val = split / 'Train', split / 'Val'
        else:
            from experiments.bg_beta_split import make_holdout
            train, val = make_holdout(train, split, args.holdout)
    if args.action == 'train':
        if len({p.resolve() for p in (train, val, test)}) != 3:
            raise ValueError('Train, Val and Test must be separate directories')
        if not args.dry_run and (not train.is_dir() or not val.is_dir()):
            raise ValueError(f'Need training and validation data at {train}, {val}. '
                             'Set BG_TRAIN/BG_VAL or pass --holdout N.')
    if args.action == 'eval' and not args.dry_run and not test.is_dir():
        raise ValueError(f'Missing test data at {test}. Set BG_TEST.')
    return train, val, test


def command(args, dirs, run, scheme, seed, extra, *, module=None, emit_scheme=True):
    train, val, test = dirs
    baseline = scheme == 'baseline'
    if module is None:
        module = 'experiments.bg_local' if baseline else 'experiments.bg_beta'
    cmd = [sys.executable, '-m', module, args.action, '--seed', str(seed)]
    protocol = PROTOCOL[args.dataset]
    if args.action == 'eval':
        config_file, best = run / 'config.json', run / 'best.pt'
        if not args.dry_run and not (best.is_file() and config_file.is_file()):
            raise ValueError(f'Need config.json and best.pt under {run}')
        cfg = json.loads(config_file.read_text()) if config_file.is_file() else {}
        if cfg.get('scheme', scheme) != scheme or cfg.get('seed', seed) != seed:
            raise ValueError(f'Unexpected saved scheme or seed in {config_file}')
        for key in ('train_dir', 'val_dir'):
            if cfg.get(key) and Path(cfg[key]).resolve() == test.resolve():
                raise ValueError(f'{test} was used for {key} in {run}')
        cmd += ['--val-dir', str(test), '--checkpoint', str(best),
                '--eval-protocol', cfg.get('eval_protocol', protocol), '--alpha', str(cfg.get('alpha', 1.))]
        if cfg.get('gt_mean', args.dataset == 'v1'):
            cmd.append('--gt-mean')
        if cfg.get('lpips') and '--lpips' not in extra:
            cmd.append('--lpips')
        return cmd + extra

    resume = (run / 'latest.pt').is_file()
    cmd += ['--train-dir', str(train), '--val-dir', str(val), '--out', str(run),
            '--eval-every', '10', '--lr', '0.0001', '--hvi-weight', '1', '--perceptual-weight', '0.01',
            '--local-mode', 'joint', '--eval-protocol', protocol, *PRESETS[args.dataset]]
    if args.dataset == 'v1':
        cmd.append('--gt-mean')
    if emit_scheme and not baseline:
        cmd += ['--scheme', scheme]
    if resume:
        cmd.append('--resume')
    return cmd + extra_options(extra, baseline, resume)


BETA_METRICS = ('beta_mean', 'beta_spatial_std', 'gray_fit_rate', 'pair_valid_fraction', 'real_pair_fraction')


def summarize(run, diagnostics=BETA_METRICS):
    history = run / 'metrics.jsonl'
    rows = [json.loads(line) for line in history.read_text().splitlines() if line] if history.is_file() else []
    best = max((row for row in rows if 'psnr' in row), key=lambda row: row['psnr'], default={})
    columns = ('psnr', 'ssim', 'lpips', *diagnostics)
    return {'last_epoch': rows[-1]['epoch'] if rows else 0, 'best_epoch': best.get('epoch'),
            **{key: best.get(key) for key in columns}}


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, newline='', delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stream.name, path)
    print(path, flush=True)


def launch(argv, *, description, choices, defaults, build_command, diagnostics):
    """Share the split, run layout, and validation/test reporting across BG suites."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument('action', choices=('train', 'eval', 'summary'))
    parser.add_argument('dataset', choices=tuple(PRESETS))
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--schemes', nargs='+', choices=choices, default=defaults)
    parser.add_argument('--seeds', nargs='+', type=int, default=[int(os.getenv('BG_SEED') or 1140625143)])
    parser.add_argument('--holdout', type=int, help='Reserve N distinct training targets and all their matching inputs as Val')
    parser.add_argument('--dry-run', action='store_true')
    argv = sys.argv[1:] if argv is None else argv
    stop = argv.index('--') if '--' in argv else len(argv)
    args, extra = parser.parse_args(argv[:stop]), argv[stop+1:]
    if args.holdout is not None and (args.action != 'train' or args.holdout < 1):
        parser.error('--holdout needs a positive count and action train')
    reserved = ('--scheme', '--seed', '--out', '--train-dir', '--val-dir', '--checkpoint', '--resume')
    for arg in extra:
        key = arg.split('=')[0]
        if key.startswith('--') and any(name.startswith(key) for name in reserved):
            parser.error(f'{key} is controlled by the launcher')
        if args.action == 'eval' and key.startswith('--') and key not in ('--device', '--lpips'):
            parser.error('eval only accepts --device and --lpips after --')
    if args.action == 'summary' and extra:
        parser.error('summary does not take runner options')

    root = args.out / args.dataset
    rows = []
    try:
        dirs = split_dirs(args, root)
        for seed in dict.fromkeys(args.seeds):
            for scheme in dict.fromkeys(args.schemes):
                run = root / scheme / f'seed_{seed}'
                row = {'dataset': args.dataset, 'scheme': scheme, 'seed': seed}
                if args.action != 'summary':
                    cmd = build_command(args, dirs, run, scheme, seed, extra)
                    print(shlex.join(cmd), flush=True)
                    if args.dry_run:
                        continue
                    if args.action == 'train':
                        subprocess.run(cmd, check=True)
                    else:
                        proc = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
                        print(proc.stdout, end='', flush=True)
                        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
                        row.update(best_epoch=summarize(run)['best_epoch'], psnr=metrics['psnr'],
                                   ssim=metrics['ssim'], lpips=metrics.get('lpips'))
                if args.action != 'eval':
                    row.update(summarize(run, diagnostics))
                rows.append(row)
    except ValueError as exc:
        parser.error(str(exc))
    if rows:
        if args.dry_run:
            print(json.dumps(rows))
        else:
            save_csv(root / ('test.csv' if args.action == 'eval' else 'summary.csv'), rows)


def main(argv=None):
    launch(argv, description=__doc__, choices=(*SCHEMES, 'baseline'), defaults=SCHEMES,
           build_command=command, diagnostics=BETA_METRICS)


if __name__ == '__main__':
    main()
