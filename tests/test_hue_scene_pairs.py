"""The exposure loss must compare aligned, distinct low-light observations."""
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from experiments.hue_scene_pairs import ScenePairs
from experiments.runner import Pairs


class ScenePairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(random.setstate, random.getstate())
        self.root = Path(self.tmp.name)
        for name in ('Low', 'Normal'):
            (self.root / name).mkdir()
        pattern = (np.arange(13 * 19) % 60).reshape(13, 19).astype(np.uint8)
        self.pattern = np.repeat(pattern[..., None], 3, axis=-1)

    def pair(self, i, low, target, ext='png'):
        Image.fromarray(low).save(self.root / 'Low' / f'low{i}.{ext}')
        Image.fromarray(target).save(self.root / 'Normal' / f'normal{i}.{ext}')

    def test_aligned_and_same_augmentation_as_baseline(self):
        p = self.pattern
        self.pair(0, p, p + 100)
        self.pair(1, p + 20, p + 100, 'bmp')
        self.pair(2, p + 40, p + 101)
        for crop in (0, 8):
            pairs = ScenePairs(self.root, crop)
            self.assertEqual((len(pairs), pairs.paired_count, pairs.paired_groups), (3, 2, 1))
            base = Pairs(self.root, crop, full_image_training=not crop)
            for i in range(3):
                random.seed(i)
                primary, gt = base[i]
                state = random.getstate()
                random.seed(i)
                low, other, valid, target = pairs[i]
                self.assertEqual(state, random.getstate())
                self.assertEqual(valid.dtype, torch.bool)
                self.assertEqual(valid.shape, ())
                self.assertEqual(valid.item(), i < 2)
                self.assertEqual(low.shape[-2:], (8, 8) if crop else (16, 24))
                torch.testing.assert_close(low, primary)
                torch.testing.assert_close(target, gt)
                offset = (20, -20, 0)[i]
                torch.testing.assert_close(other, low + offset / 255.)

    def test_rotate_distinct_peers_and_replay_after_resume(self):
        p = self.pattern
        levels = (0, 0, 10, 20)
        for i, delta in enumerate(levels):
            self.pair(i, p + delta, p + 100)
        pairs = ScenePairs(self.root, seed=22)
        self.assertEqual(pairs.paired_count, len(levels))
        for i, level in enumerate(levels):
            seen = []
            for epoch in (7, 8, 7):
                pairs.set_epoch(epoch)
                low, other, valid, _ = pairs[i]
                self.assertTrue(valid)
                seen.append(level + round(255 * (other - low).mean().item()))
            self.assertEqual(set(seen), set(levels) - {level})
            self.assertEqual(seen[0], seen[-1])

    def test_duplicate_lows_and_reshaped_targets_do_not_form_pairs(self):
        p = self.pattern
        self.pair(0, p, p + 100)
        self.pair(1, p, p + 100, 'bmp')
        self.pair(2, p.reshape(19, 13, 3) + 20, (p + 100).reshape(19, 13, 3))
        with self.assertRaisesRegex(ValueError, 'No exposure pairs'):
            ScenePairs(self.root)

    def test_rejects_wrong_size_peer(self):
        p = self.pattern
        self.pair(0, p, p + 100)
        self.pair(1, p[:, :12], p + 100)
        with self.assertRaisesRegex(ValueError, 'Size mismatch'):
            ScenePairs(self.root)
