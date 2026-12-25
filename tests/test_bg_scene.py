import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments import bg_relation, runner
from experiments import bg_scene as bg
from experiments import scene_calibration as sc


class SceneCalibrationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.low = 0.4 * torch.rand(2, 3, 16, 24)
        self.low[0, :, :3] = 0.0
        self.low[1, :, :3] = 0.1

    def test_target_is_complementary_and_invalid_regions_are_masked(self):
        p = torch.full_like(self.low, 0.25)
        gt = p.clone()
        gt[..., 12:] *= 1.2
        logs, mask = sc.target_logs(p, gt, 'scene')
        self.assertTrue(mask.all())
        torch.testing.assert_close(logs[:, 0].exp(), torch.full_like(logs[:, 0], 1.2))
        torch.testing.assert_close(logs[:, 1], torch.zeros_like(logs[:, 1]))
        torch.testing.assert_close(logs[:, 2], logs[:, 3])
        self.assertFalse(logs.requires_grad)
        empty = torch.zeros_like(p)
        cal = sc.SceneGain('scene')(p, empty)
        self.assertEqual(sc.calibration_loss(cal, empty, gt, 'scene'), 0.0)

    def test_source_features_exclude_complement(self):
        net = sc.SceneGain('scene')
        torch.nn.init.normal_(net.head[-1].weight)
        a = net(self.low, self.low)
        other = self.low.clone()
        other[..., 12:] = 0.9
        b = net(other, other)
        torch.testing.assert_close(a.estimates[:, 0], b.estimates[:, 0])
        self.assertFalse(torch.allclose(a.estimates[:, 1], b.estimates[:, 1]))

    def test_agreement_and_gain_limits(self):
        votes = torch.tensor([[[0.1], [0.1], [0.1], [-0.3]]]).expand(1, 4, 3)
        result = sc.pool_votes(votes)
        self.assertLess(result.weights[0, -1], result.weights[0, 0])
        torch.testing.assert_close(result.weights.sum(1), torch.ones(1))
        for mode in ('scene', 'cnn', 'scalar'):
            head = sc.SceneGain(mode)
            with torch.no_grad():
                head.head[-1].bias.fill_(20.0)
            v = head(self.low, self.low)
            torch.testing.assert_close(v.gain, torch.full_like(v.gain, 1.5))
            self.assertEqual(v.estimates.size(1), 4 if mode == 'scene' else 1)
            self.assertEqual(v.estimates.size(2), 1 if mode == 'scalar' else 3)

    @torch.no_grad()
    def test_same_start_and_zero_roundtrip_on_unphysical_hidden_states(self):
        torch.manual_seed(5)
        original = bg_relation.RelationCIDNet('i2_additive')
        expected = original(self.low)
        for group in bg.GROUPS:
            with self.subTest(group=group):
                torch.manual_seed(5)
                m = bg.SceneCIDNet(group)
                torch.testing.assert_close(m(self.low), expected, rtol=0, atol=0)
                m.trans.gated2 = True
                m.trans.alpha = 0.8
                out = m(self.low)
                torch.testing.assert_close(out, expected * 0.8)
                self.assertLessEqual(out.max(), 0.8)
        hidden = torch.randn_like(self.low)
        p = original.decode_color(hidden, None)
        for mode in ('i', 'hv', 'hvi'):
            acted = sc.adjusted_state(original, hidden, p, torch.ones(2, 3, 1, 1), mode)
            torch.testing.assert_close(acted, hidden, rtol=0, atol=0)

    @torch.no_grad()
    def test_separate_actions_and_i2_weights(self):
        m = bg.SceneCIDNet()
        p = 0.05 + self.low
        x = m.encode_color(p, None)
        g = torch.tensor([0.87, 1.14, 1.1])[None, :, None, None]
        base = m.encode_color(g * p, None)
        h = sc.adjusted_state(m, x, p, g, 'hvi')
        i = sc.adjusted_state(m, x, p, g, 'i')
        c = sc.adjusted_state(m, x, p, g, 'hv')
        torch.testing.assert_close(h, base)
        torch.testing.assert_close(m.decode_color(h, None), p * g)
        torch.testing.assert_close(c[:, 2:], x[:, 2:])
        torch.testing.assert_close(i[:, 2:], h[:, 2:])

        def hs(a):
            return a[:, :2] / m.radius(a[:, 2:])

        torch.testing.assert_close(hs(i), hs(x))
        torch.testing.assert_close(hs(c), hs(base))
        weights = sc.i2_weights(g)
        expected = (weights * p.square()).sum(1, keepdim=True).sqrt() * m.encode_light(
            g, g.amax(1, keepdim=True), None
        )
        torch.testing.assert_close(base[:, 2:], expected)

    @torch.no_grad()
    def test_eval_swap_uses_same_gains_without_target_or_reloading(self):
        m = bg.SceneCIDNet('scene_rgb').eval()
        m.calibrator.head[-1].bias.copy_(torch.tensor([-0.3, 0.2, 0.1]))
        with patch('builtins.print'):
            r = m.predict(*m.input_features(self.low))
            for site in ('rgb', 'i', 'hv', 'hvi'):
                args = SimpleNamespace(command='eval', apply_at=site)
                bg.setup_run(m, args, {}, None)
                after = m.predict(*m.input_features(self.low))
                torch.testing.assert_close(r.calibration.gain, after.calibration.gain, rtol=0, atol=0)
                torch.testing.assert_close(r.preview, after.preview)
            with self.assertRaises(ValueError):
                bg.setup_run(bg.SceneCIDNet('cnn_rgb'), args, {}, None)

    def test_gradient_checks_without_optimizer_steps(self):
        obj = runner.Objective(0.0, ssim_weight=0.0, edge_weight=0.0)
        for group in bg.GROUPS:
            with self.subTest(group=group):
                m = bg.SceneCIDNet(group)
                args = SimpleNamespace(calibration_weight=0.01)
                loss = bg.backward(m, self.low, torch.rand_like(self.low), obj, args)
                self.assertTrue(torch.isfinite(loss))
                for k, p in m.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all(), k)
                stats = bg.after_epoch(m, args, 0)
                if m.mode:
                    self.assertGreater(m.calibrator.head[-1].bias.grad.abs().sum(), 0.0)
                    self.assertEqual(stats['gain_rgb_mean'], [1.0, 1.0, 1.0])
                self.assertFalse(m.epoch_stats)

    def test_loss_checks(self):
        for weight in (-0.1, float('nan'), float('inf')):
            args = SimpleNamespace(command='train', diagnostics=False, apply_at=None, calibration_weight=weight)
            with self.assertRaisesRegex(ValueError, 'calibration-weight'):
                bg.setup_run(None, args, {}, None)
