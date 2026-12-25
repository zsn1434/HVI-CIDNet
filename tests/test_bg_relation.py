import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch.nn import functional as F

from experiments import ay, bg_relation as bg, bg_unified, runner
from experiments.bg_order import CODE, OrderGuide, center_ring, differences, ring_alpha, saturation


def contrast():
    x = torch.full((1, 1, 16, 24), .2)
    x[..., 12:] = .7
    return x


class OrderTest(unittest.TestCase):
    def test_ring_excludes_center_and_exterior(self):
        x = torch.arange(9.).reshape(1, 1, 3, 3)
        center, ring = center_ring(bg.expand_blocks(x))
        torch.testing.assert_close(center, x)
        self.assertAlmostEqual(ring[0, 0, 0, 0].item(), (1 + 3 + 4) / 3, places=5)
        self.assertEqual(ring[0, 0, 1, 1].item(), 4)
        one = torch.ones(1, 1, 2, 2)
        torch.testing.assert_close(*center_ring(one))
        for h, w in [(1, 1), (4, 4), (3, 2)]:
            d = differences(torch.rand(2, 3, h, w))
            self.assertEqual(d.shape, (2, 6, h, w))
            self.assertFalse(d.any())

    def test_analytic_coordinate_clips_and_never_uses_target(self):
        rgb = torch.full((1, 3, 6, 6), .9)
        rgb[:, :, 2:4, 2:4] = torch.tensor([.4, .1, .1]).reshape(1, 3, 1, 1)
        self.assertEqual(ring_alpha(rgb)[0, 0, 1, 1], 1.)
        self.assertFalse(ring_alpha(torch.zeros_like(rgb)).any())
        for name in ('ring_y_additive', 'smooth_y_additive', 'ring_ay_additive'):
            model = bg.RelationCIDNet(name)
            with patch.object(model, 'encode_intensity_input', side_effect=lambda low, i: i):
                state, stem, beta, _ = model.input_features(rgb)
            if name == 'ring_ay_additive':
                torch.testing.assert_close(stem, state[:, 2:])
                self.assertEqual(beta[0, 0, 2, 2], 0.)
            else:
                self.assertIsNone(beta)
                torch.testing.assert_close(state[:, 2:], ay.luma(rgb))
            value = (.9 + .299 * .4 + .701 * .1) / 2 if 'smooth' in name else .4
            self.assertAlmostEqual(stem[0, 0, 2, 2].item(), value, places=5)

    def test_only_reversals_vote_symmetrically_and_gt_ties_are_ignored(self):
        low = contrast()
        guide = OrderGuide(CODE)
        update, votes = guide(low, 1 - low)
        self.assertFalse(update.any())
        self.assertEqual(votes.active.sum(), 4 * 8)
        self.assertFalse(votes.active[:, 1].any())
        self.assertFalse(votes.active[:, 0, :, -4:].any())
        with torch.no_grad():
            guide.net[-1].bias.fill_(2)
        update, votes = guide(low, 1 - low)
        self.assertLess(update[..., 2:6].max(), 0.)
        self.assertGreater(update[..., 6:10].min(), 0.)
        self.assertFalse(update[..., :2].any())
        self.assertFalse(update[..., -2:].any())
        torch.testing.assert_close(update.sum(), torch.tensor(0.))
        self.assertLess(votes.loss(low, 4 * CODE), votes.loss(1 - low, 4 * CODE))
        self.assertEqual(votes.loss(low * .001, 4 * CODE), 0.)
        self.assertFalse(guide(low, low)[0].any())
        self.assertFalse(guide(low * .001, 1 - low)[0].any())
        self.assertFalse(guide(torch.zeros_like(low), low)[1].active.any())
        rotated, _ = guide(low.mT, (1 - low).mT)
        torch.testing.assert_close(rotated.mT, update)
        votes.loss(low, 4 * CODE).backward()
        self.assertLess(guide.net[-1].bias.grad, 0.)

    def test_surrounding_reversal_vetoes_pair(self):
        low = 1 - contrast()
        low[..., 4:6, 4:6] = .1
        low[..., 4:6, 12:14] = .8
        _, votes = OrderGuide(CODE)(low, 1 - low)
        self.assertFalse(votes.active[0, 0, 2, 2])


class RelationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(124)
        self.rgb = torch.rand(2, 3, 16, 24)
        self.rgb[0, :, :2] = 0.
        self.rgb[1, :, :2] = .25
        self.rgb[1, :, 2:4] = torch.tensor([1., 0., 0.])[:, None, None]

    @torch.no_grad()
    def test_i2_baseline_and_initial_extensions_match_original_exactly(self):
        torch.manual_seed(39)
        ref = bg_unified.UnifiedCIDNet('i2_additive')
        ref.coarse[-1].bias.copy_(torch.tensor([.02, -.06, .05]))
        ref.fine[-1].bias.copy_(torch.tensor([.01, .02]))
        expected = ref(self.rgb)
        for group in ('i2_additive', 'i2_coarse', 'i2_fine', 'i2_joint'):
            with self.subTest(group=group):
                torch.manual_seed(39)
                model = bg.RelationCIDNet(group)
                model.coarse[-1].bias.copy_(ref.coarse[-1].bias)
                model.fine[-1].bias.copy_(ref.fine[-1].bias)
                base = {k: v for k, v in model.state_dict().items() if '_order.' not in k}
                torch.testing.assert_close(base, ref.state_dict(), atol=0, rtol=0)
                torch.testing.assert_close(model(self.rgb), expected, atol=0, rtol=0)

    @torch.no_grad()
    def test_coordinate_roundtrip_and_intensity(self):
        for group, design in bg.GROUPS.items():
            with self.subTest(group=group):
                model = bg.RelationCIDNet(group)
                state, _, beta, _ = model.input_features(self.rgb)
                peak = self.rgb.amax(1, keepdim=True)
                y = ay.luma(self.rgb)
                if design.coordinate in ('max', 'y', 'i2'):
                    self.assertIsNone(beta)
                    expected = dict(max=peak, y=y, i2=ay.luma(self.rgb.square()).sqrt())[design.coordinate]
                else:
                    expected = (1 - beta) * peak + beta * y
                torch.testing.assert_close(state[:, 2:], expected)
                torch.testing.assert_close(model.decode_color(state, beta), self.rgb)
                self.assertEqual(hasattr(model, 'beta_features'), design.coordinate == 'image')

    def test_beta_predictor_consumes_full_frame_and_shared_uses_one_parameter(self):
        small = torch.rand(2, 3, 64, 64)
        image = bg.RelationCIDNet('adaptive_y_additive')
        with patch.object(image, 'beta', wraps=image.beta) as fn:
            _, _, beta, _ = image.input_features(self.rgb, small)
            fn.assert_called_once_with(small)
        shared = bg.RelationCIDNet('shared_y_additive')
        b = shared.coordinate_beta(self.rgb)
        torch.testing.assert_close(b, beta)
        self.assertEqual(b.shape, (2, 1, 1, 1))
        b.sum().backward()
        self.assertGreater(shared.shared_logit.grad, 0.)

    def test_only_hv_changes_in_color_head_and_gains_apply_to_output_only(self):
        s = contrast()
        low = torch.cat((torch.ones_like(s), 1 - s, 1 - s), 1) * .4
        model = bg.RelationCIDNet('i2_fine')
        hvi = model.encode_color(low, None)
        coarse = model.encode_color(low.flip(-1), None)
        with torch.no_grad():
            model.color_order.net[-1].bias.fill_(2.)
        delta, votes = model.color_update(low, hvi, coarse, None)
        self.assertTrue(votes.active.any())
        self.assertGreater(delta.abs().sum(), 0)
        result = model.restore(hvi, coarse - hvi, None, low)
        torch.testing.assert_close(ay.luma(result.rgb.square()).sqrt(), coarse[:, 2:])
        self.assertGreater(saturation(result.rgb)[..., 12:].mean(), saturation(low.flip(-1))[..., 12:].mean())
        result.rgb[0, 1, 4, 12:].mean().backward()
        self.assertGreater(model.color_order.net[-1].bias.grad.abs(), 0.)
        model.trans.gated = model.trans.gated2 = True
        model.trans.alpha = .8
        repeated, _ = model.color_update(low, hvi, coarse, None)
        torch.testing.assert_close(repeated, delta)
        self.assertFalse(torch.allclose(model.decode_color(hvi, None), low))

    def test_exposure_gradient_and_no_gt_at_inference(self):
        low = contrast().repeat(1, 3, 1, 1)
        model = bg.RelationCIDNet('y_coarse')
        h = model.encode_color(low, None)
        draft = model.encode_color(1 - low, None)
        result = model.restore(h, draft - h, None, low)
        self.assertTrue(result.exposure.active.any())
        self.assertIsNone(result.color)
        F.l1_loss(result.rgb, low).backward()
        self.assertLess(model.exposure_order.net[-1].bias.grad, 0.)
        with torch.no_grad():
            model.exposure_order.net[-1].bias.fill_(2.)
        corrected = model.restore(h, draft - h, None, low)
        self.assertLess(F.l1_loss(corrected.rgb, low), F.l1_loss(result.rgb, low))

    def test_all_groups_train_with_finite_gradients_and_clear_statistics(self):
        objective = runner.Objective(0., ssim_weight=0., edge_weight=0.)
        args = SimpleNamespace(order_weight=.01)
        for group, design in bg.GROUPS.items():
            with self.subTest(group=group):
                model = bg.RelationCIDNet(group)
                extra = [ay.thumbnail(self.rgb)] if design.coordinate == 'image' else []
                loss = bg.backward(model, self.rgb, *extra, torch.rand_like(self.rgb), objective, args)
                self.assertTrue(torch.isfinite(loss))
                for k, p in model.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all(), k)
                stats = bg.after_epoch(model, args, 1)
                self.assertEqual('beta_mean' in stats, design.coordinate in ('shared', 'image', 'ring'))
                self.assertEqual('exposure_coverage' in stats, design.coarse)
                self.assertEqual('color_coverage' in stats, design.fine)
                self.assertFalse(bg.after_epoch(model, args, 2))

    @torch.no_grad()
    def test_eval_diagnostics_resolve_small_beta_changes_without_altering_output(self):
        model = bg.RelationCIDNet('adaptive_y_additive').eval()
        data = MagicMock()
        data.pairs = [(Path('low01.png'), None), (Path('low02.png'), None)]
        data.__len__.return_value = 2
        predict = bg.evaluation_predictor(model, data, 'cpu', SimpleNamespace(diagnostics=True))
        values = [0.9991, 0.99911]
        with patch('builtins.print') as log:
            for index, value in enumerate(values):
                image = self.rgb[index:index+1]
                beta = torch.tensor([value]).reshape(1, 1, 1, 1)
                with patch.object(model, 'coordinate_beta', return_value=beta):
                    torch.testing.assert_close(predict(image, index), model(image), rtol=0, atol=0)
        rows = [json.loads(args[0]) for args, _ in log.call_args_list]
        self.assertEqual(rows[0]['image'], 'low01.png')
        self.assertEqual(rows[-1]['images'], 2)
        self.assertAlmostEqual(rows[-1]['beta_std'], 5.e-6, places=7)
        self.assertEqual(rows[-1]['beta_ge_0999'], 1.)
        self.assertFalse(model.epoch_stats)

    def test_training_guards(self):
        args = SimpleNamespace(command='train', l1_weight=0., ssim_weight=0.,
                               edge_weight=0., perceptual_weight=0., order_weight=.01)
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            bg.setup_run(None, args, {}, None)
        args.l1_weight = 1.
        for weight in (-1, float('inf'), float('nan')):
            args.order_weight = weight
            with self.assertRaisesRegex(ValueError, 'order-weight'):
                bg.setup_run(None, args, {}, None)


if __name__ == '__main__':
    unittest.main()
