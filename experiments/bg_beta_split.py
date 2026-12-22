"""Deterministic validation split. Captures with identical decoded targets stay together."""
import json
import tempfile
from pathlib import Path

from experiments.bg_beta_data import _identity
from experiments.runner import Pairs


def make_holdout(train_dir, split_dir, n):
    source, dest = Path(train_dir).resolve(), Path(split_dir)
    pairs = Pairs(source).pairs
    ids = [_identity(gt) for _, gt in pairs]
    unique = sorted(set(ids), key=lambda x: (x[1], x[0]))
    if not 0 < n < len(unique):
        raise ValueError(f'--holdout must be between 1 and {len(unique)-1} ({len(unique)} distinct targets)')
    validation = set(unique[:n])
    links, records = {}, []
    for (low, gt), identity in zip(pairs, ids):
        subset = 'Val' if identity in validation else 'Train'
        links[Path(subset, 'Low', low.name)] = low
        links[Path(subset, 'Normal', gt.name)] = gt
        records.append([subset, low.name, gt.name, list(identity[0]), identity[1].hex()])
    spec = {'source': str(source), 'holdout': n, 'pairs': records}
    if dest.exists():
        manifest = dest / 'manifest.json'
        if not manifest.is_file() or json.loads(manifest.read_text()) != spec:
            raise ValueError(f'Incompatible {dest}. Reuse the same data and --holdout or choose a new output.')
        actual = {p.relative_to(dest) for p in dest.glob('*/*/*')}
        if actual != set(links) or any(not (dest / p).is_symlink() or (dest / p).resolve() != src.resolve()
                                       for p, src in links.items()):
            raise ValueError(f'Split links in {dest} have changed. Use a new output.')
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / 'split'
            for rel, src in links.items():
                (staged / rel).parent.mkdir(parents=True, exist_ok=True)
                (staged / rel).symlink_to(src)
            (staged / 'manifest.json').write_text(json.dumps(spec, indent=2) + '\n')
            staged.rename(dest)
    print(f'Validation: {n} distinct targets, {sum(i in validation for i in ids)} of {len(ids)} pairs', flush=True)
    return dest / 'Train', dest / 'Val'
