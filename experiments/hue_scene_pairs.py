"""Training views that share a pixel-identical normal-exposure reference."""
from collections import defaultdict
from hashlib import sha256

from PIL import Image
import torch

from experiments import runner


def _rgb_key(path):
    # Compare what the model reads, independent of filenames or PNG metadata.
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        return rgb.size, sha256(rgb.tobytes()).digest()


class ScenePairs(runner.Pairs):
    """Keep every primary example; only distinct observations can be peers."""

    def __init__(self, root, crop=0, *, seed=0):
        super().__init__(root, crop, full_image_training=(crop == 0))
        self.seed = seed
        self.epoch = 0
        groups = defaultdict(list)
        for i, (_, target) in enumerate(self.pairs):
            groups[_rgb_key(target)].append(i)

        self._views = [None] * len(self.pairs)
        self.paired_count = self.paired_groups = 0
        for (size, _), indices in groups.items():
            if len(indices) < 2:
                continue
            distinct = defaultdict(list)
            for i in indices:
                path = self.pairs[i][0]
                low_size, digest = _rgb_key(path)
                if low_size != size:
                    raise ValueError(f'Size mismatch for {self.pairs[i]}')
                distinct[digest].append(i)
            if len(distinct) < 2:
                continue
            self.paired_groups += 1
            self.paired_count += len(indices)
            # Duplicates keep their normal training slots but never pair together.
            representatives = tuple(ids[0] for ids in distinct.values())
            for position, ids in enumerate(distinct.values()):
                for i in ids:
                    self._views[i] = (representatives, position)
        if not self.paired_groups:
            raise ValueError(f'No exposure pairs in {root}. Need distinct low images '
                             'with pixel-identical RGB targets in the training split.')

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        view = self._views[index]
        if view is None:
            low, target = super().__getitem__(index)
            return low, low, torch.tensor(False), target

        # Cycle through all other observations without consuming augmentation RNG.
        group, position = view
        offset = 1 + (self.seed + self.epoch) % (len(group) - 1)
        peer = group[(position + offset) % len(group)]
        low, target, other = self.load_images((*self.pairs[index], self.pairs[peer][0]))
        return low, other, torch.tensor(True), target
