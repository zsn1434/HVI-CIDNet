import unittest

import numpy as np

from experiments import observe_bg_scene as probe
from experiments.scene_rules import candidates


class FrozenDiagnosticsTest(unittest.TestCase):
    def test_matching_rgb_only_change(self):
        p = np.array([[[0, 0, 0], [12, 10, 20], [0, 30, 0]]], dtype=np.float32)
        gains = np.array([1.2, 0.8, 1.1], dtype=np.float32)
        ratio = probe.brightness_ratio(p, gains)
        self.assertEqual(ratio[0, 0, 0], 1)
        np.testing.assert_allclose((p * ratio) ** 2 @ probe.W, (p * gains) ** 2 @ probe.W, rtol=1e-6)
        np.testing.assert_allclose(probe.brightness_ratio(p, np.ones(3)), 1)

    def test_repeated_uniform_views_and_black(self):
        for value in (80.0, 0.0):
            p = np.full((400, 600, 3), value, np.float32)
            v = np.full((6, 120, 120, 3), value, np.float32)
            windows = [(j, i) for j in (0, 160) for i in (0, 180, 360)]
            z = dict(coarse=p, draft=p, windows=windows, cv=v, yv=v, cs=v[:3], ys=v[:3])
            g, spread, votes = candidates(p, z)
            self.assertEqual(len(g), 21)
            self.assertEqual(spread, 0)
            np.testing.assert_allclose(votes, 1)
            np.testing.assert_allclose(g['neutral'], 1, atol=2e-7)
            for gain in g.values():
                self.assertTrue(np.isfinite(gain).all())
                self.assertTrue(((gain >= 2 / 3) & (gain <= 1.5)).all())

    def test_reference_gain_is_joined_by_image(self):
        gt = [
            probe.row(k, tag, [v] * 3)
            for k, v in [('a', 1.0), ('b', 1.2)]
            for tag in ('oracle_coarse', 'oracle_full')
        ]
        predictions = [probe.row('b', 'sample', [1.2] * 3), probe.row('a', 'sample', [1.0] * 3)]
        for record in probe.gain_errors(predictions, gt):
            self.assertEqual(record['relpct'], 0)
            self.assertEqual(record['agree'], 1)
            self.assertEqual(record['n'], 3)

    def test_paired_score_and_scene_weighting(self):
        rows = []
        for k, group, delta in [('x', 0, 2), ('y', 0, 2), ('z', 1, -2)]:
            for tag, path, score in [('identity', 'rgb', 25), ('a', 'rgb', 24), ('a', 'i', 25 + delta)]:
                rows.append(dict(image=k, group=group, method=tag, path=path, psnr=score, color=0))
        r = probe.summarize(rows)[-1]
        self.assertAlmostEqual(r['delta'], 2 / 3)
        self.assertEqual(r['groupDelta'], 0)
        self.assertEqual(r['groupVsRGB'], 1)
        self.assertEqual(r['wins'], 2)
