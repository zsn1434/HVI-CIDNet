import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from experiments.aa import ContextCrops, thumbnail
from experiments.bg_beta_data import BetaPairs


class BetaPairsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(random.setstate, random.getstate())
        self.train = Path(temp.name) / 'Train'
        self.args = SimpleNamespace(train_dir=self.train, scheme='multi', crop=16, exposure_source='auto')
        self.base = np.arange(31 * 37 * 3, dtype=np.uint8).reshape(31, 37, 3) % 80

    def write(self, key, low, gt, folder='Train'):
        root = self.train.parent / folder
        for name, pixels in [('Low', low), ('Normal', gt)]:
            (root / name).mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(root / name / f'{name}{key}.png', compress_level=key % 10)

    def test_real_pair_preserves_alignment_and_baseline_rng(self):
        self.write(1, self.base, self.base + 100)
        self.write(2, self.base + 30, self.base + 100)
        self.args.exposure_source = 'real'
        for self.args.crop in (16, 0):
            with self.subTest(crop=self.args.crop):
                pairs = BetaPairs(self.args)
                for i, diff in enumerate((30, -30)):
                    random.seed(8)
                    x, small, y = ContextCrops(self.args)[i]
                    state = random.getstate()
                    random.seed(8)
                    a, a64, y64, b, b64, real, target = pairs[i]
                    self.assertEqual(random.getstate(), state)
                    self.assertTrue(real.item())
                    torch.testing.assert_close(a, x)
                    torch.testing.assert_close(a64, small)
                    torch.testing.assert_close(target, y)
                    torch.testing.assert_close(b, x + diff / 255)
                    torch.testing.assert_close(b64, small + diff / 255)
                    torch.testing.assert_close(y64, small + (100 - i * 30) / 255)
                    self.assertEqual(a.shape[-2:], (16, 16) if self.args.crop else (32, 40))

    def test_mixed_batch_never_searches_other_splits_or_accepts_copies(self):
        self.write(1, self.base, self.base + 100)
        self.write(2, self.base + 30, self.base + 100)
        self.write(3, self.base, self.base + 101)
        self.write(4, self.base, self.base + 101)
        self.write(5, self.base + 60, self.base + 101, folder='Test')
        self.args.crop = 0
        with patch('builtins.print') as log:
            pairs = BetaPairs(self.args)
            self.assertIn('real=2, synthetic=2', log.call_args[0][0])
        low, _, _, other, small, real, _ = next(iter(DataLoader(pairs, batch_size=4)))
        self.assertEqual(real.tolist(), [True, True, False, False])
        self.assertEqual(real.dtype, torch.bool)
        torch.testing.assert_close(other[2:], ((low[2:] * 255).round() // 2) / 255)
        torch.testing.assert_close(small, thumbnail(other))
        self.args.exposure_source = 'real'
        with self.assertRaisesRegex(ValueError, '2/4'):
            BetaPairs(self.args)

    def test_explicit_synthetic_and_non_multi_skip_indexing(self):
        self.write(1, self.base, self.base + 100)
        self.write(2, self.base + 30, self.base + 100)
        with patch('experiments.bg_beta_data._siblings', side_effect=AssertionError):
            self.args.exposure_source = 'synthetic'
            low, _, _, other, small, real, _ = BetaPairs(self.args)[0]
            self.assertFalse(real.item())
            self.assertEqual(small.shape, (3, 64, 64))
            torch.testing.assert_close(other, ((low * 255).round() // 2) / 255)
            self.args.scheme = 'pixel'
            _, _, target_small, other, small, real, _ = BetaPairs(self.args)[0]
            self.assertEqual(target_small.shape, (3, 64, 64))
            self.assertFalse(real.item())
            self.assertEqual(other.numel() + small.numel(), 0)

    def test_holdout_is_grouped_deterministic_and_rejects_edits(self):
        from experiments.bg_beta_split import make_holdout
        from experiments.runner import Pairs

        for i in range(6):
            self.write(i, self.base + i, self.base + 100 + i // 2)
        split = self.train.parent / 'fixed'
        train, val = make_holdout(self.train, split, 1)
        self.assertEqual((len(Pairs(train)), len(Pairs(val)), len(Pairs(self.train))), (4, 2, 6))
        self.assertEqual(make_holdout(self.train, split, 1), (train, val))
        a, b = [int(x.stem[3:]) for x, _ in Pairs(val).pairs]
        self.assertEqual(a // 2, b // 2)
        for n in (0, 2, 3):
            with self.assertRaises(ValueError):
                make_holdout(self.train, split, n)
        path = Pairs(val).pairs[0][0]
        self.assertTrue(path.is_symlink())
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'links'):
            make_holdout(self.train, split, 1)
        self.assertEqual(len(Pairs(self.train)), 6)
