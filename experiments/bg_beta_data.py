"""Aligned training data for BG Local's per-pixel beta experiments."""
from collections import defaultdict
from hashlib import sha256

import torch
from PIL import Image

from experiments.aa import ContextCrops, thumbnail


def _identity(path):
    with Image.open(path) as im:
        return im.size, sha256(im.convert('RGB').tobytes()).digest()


def _siblings(pairs):
    """Cycle over distinct low captures within each exact training GT group."""
    scenes = defaultdict(list)
    for low, target in pairs:
        scenes[_identity(target)].append(low)
    siblings = {}
    for paths in scenes.values():
        if len(paths) < 2:
            continue
        captures = defaultdict(list)
        for path in paths:
            captures[_identity(path)].append(path)
        groups = list(captures.values())
        if len(groups) > 1:
            for i, duplicates in enumerate(groups):
                other = groups[(i + 1) % len(groups)][0]
                siblings.update((path, other) for path in duplicates)
    return siblings


def _darker(x):
    """Deterministic 8-bit code-value halving, not a simulated camera exposure."""
    return (x * 255).round().div(2).floor().div(255)


class BetaPairs(ContextCrops):
    def __init__(self, args):
        super().__init__(args)
        self.multi = args.scheme == 'multi'
        self.siblings = {}
        if not self.multi:
            return
        source = args.exposure_source
        if source not in ('real', 'auto', 'synthetic'):
            raise ValueError(f'Unknown exposure source: {source}')
        if source != 'synthetic':
            self.siblings = _siblings(self.pairs)
        missing = len(self) - len(self.siblings)
        if source == 'real' and missing:
            raise ValueError(f'--exposure-source real: {missing}/{len(self)} training inputs lack '
                             'a distinct low image with the same decoded RGB target')
        print(f'Multi-exposure training ({source}): real={len(self.siblings)}, '
              f'synthetic={missing} (8-bit code values halved)', flush=True)

    def load_images(self, paths):
        other = self.siblings.get(paths[0])
        if other is None:
            return super().load_images(paths)
        low, target, companion = super().load_images((*paths, other))
        if companion.shape != low.shape:
            raise ValueError(f'Mismatched training captures: {paths[0]} and {other}')
        # ContextCrops applies exactly the same flips, crop and padding to both views.
        return torch.cat((low, companion), dim=0), target

    def pack(self, low_crop, gt_crop, low, target, box):
        is_real = low.shape[0] == 6
        if is_real:
            low_crop, companion = low_crop.chunk(2, dim=0)
            low, other = low.chunk(2, dim=0)
        elif self.multi:
            companion = _darker(low_crop)
            other = companion if low_crop is low else _darker(low)
        else:
            companion = low.new_empty(0)
        other_small = thumbnail(other[None])[0] if self.multi else low.new_empty(0)
        return (low_crop, thumbnail(low[None])[0], thumbnail(target[None])[0],
                companion, other_small, torch.tensor(is_real), gt_crop)
