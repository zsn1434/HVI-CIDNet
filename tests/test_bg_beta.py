import argparse
import unittest

import torch

from experiments import bg_beta, bg_local
from experiments.aa import thumbnail
from experiments.beta_axis import (
    coordinates,
    gray_response,
    lookup,
    masked_error,
    response_error,
)


def settings(scheme):
    parser = argparse.ArgumentParser()
    bg_beta.options(parser)
    return parser.parse_args(['--scheme', scheme])


class TestAxis(unittest.TestCase):
    def test_linear_table_axis_order_and_gradient(self):
        knots = torch.linspace(0., 1., 8, dtype=torch.float64)
        a, b, c = torch.meshgrid(knots, knots, knots, indexing='ij')
        table = (a + 3 * b + 7 * c).requires_grad_()
        points = torch.rand(2, 3, 4, 5, dtype=table.dtype)
        values = lookup(table, points)
        torch.testing.assert_close(values[:, 0], points[:, 0] + 3 * points[:, 1] + 7 * points[:, 2])
        values.sum().backward()
        self.assertAlmostEqual(table.grad.sum().item(), values.numel())

    def test_gray_curve_and_invalid_pairs(self):
        low = torch.linspace(.04, .35, 64).view(1, 1, 1, 64).expand(1, 3, 64, 64)
        low = torch.cat([low, torch.zeros_like(low), torch.full_like(low, .05)])
        high = 2 * low + .5 / 255
        curve = gray_response(low, high)
        self.assertEqual(curve.valid.flatten().tolist(), [True, False, False])
        # With these neutral pixels all robust weights are equal. The slope is
        # slightly below one due to the fixed ridge towards 0.7.
        logx = (low[0, 0] * 255 + .5).log2()
        var = logx.var(unbiased=False)
        expected = (var + .02 * .7) / (var + .02)
        self.assertAlmostEqual(curve.slope[0].item(), expected.item(), places=5)
        beta = torch.rand_like(low[:, :1], requires_grad=True)
        for ref in ('mid', 'max', 'y'):
            err, mask = response_error(low, high, beta, curve, ref)
            self.assertFalse(mask[1:].any())
            self.assertTrue(torch.isfinite(err).all())
            torch.testing.assert_close(err[0, 0], (expected - 1) * (logx - logx.mean()), atol=3.e-6, rtol=0)
            self.assertEqual(masked_error(err[1:], mask[1:]).item(), 0.)
        masked_error(err, mask).backward()
        self.assertLess(beta.grad.abs().max().item(), 1.e-7)

    def test_no_spatial_grid_for_pixel_or_context(self):
        x = torch.rand(1, 3, 24, 31)
        for context in (True, False):
            full = coordinates(x, context=context)
            margin = 8 if context else 0
            cropped = coordinates(x[..., 1:, 1:], context=context)
            torch.testing.assert_close(full[..., 1 + margin:, 1 + margin:], cropped[..., margin:, margin:])


class TestBetaModel(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(10)

    def test_hybrid_initially_reproduces_learned_image_beta_and_original_output(self):
        base = bg_local.LocalCIDNet().eval()
        model = bg_beta.BetaCIDNet().eval()
        bg_beta.configure(model, vars(settings('hybrid')))
        with torch.no_grad():
            base.beta_out.weight.normal_()
            base.beta_out.bias.fill_(.4)
            missing, extra = model.load_state_dict(base.state_dict(), strict=False)
            self.assertEqual((missing, extra), (['beta_table'], []))
            x = torch.rand(2, 3, 16, 24)
            torch.testing.assert_close(base(x), model(x))
            beta = model.beta_map(x)
            torch.testing.assert_close(beta, base.beta(thumbnail(x)).expand_as(beta))

    def test_spatial_coordinate_inverse(self):
        model = bg_beta.BetaCIDNet().eval()
        x = torch.rand(2, 3, 16, 24)
        x[..., 0, 0] = 0
        with torch.no_grad():
            model.beta_table.normal_(std=2.)
            beta = model.beta_map(x)
            self.assertGreater(beta.std().item(), .01)
            actual = model.decode_color(model.encode_color(x, beta), beta)
            torch.testing.assert_close(x, actual, atol=2.e-5, rtol=1.e-5)

    def test_five_training_paths(self):
        x = torch.rand(2, 3, 16, 24) * .4
        target, other = .02 + x * 1.8, .5 * x
        for scheme in bg_beta.SCHEMES:
            with self.subTest(scheme=scheme):
                args = settings(scheme)
                model = bg_beta.BetaCIDNet()
                bg_beta.configure(model, vars(args))
                train = bg_beta.BetaTraining()
                train.before_epoch(model, args, 1)
                loss = train.backward(model, x, thumbnail(x), thumbnail(target), other, thumbnail(other),
                                      torch.tensor([False, False]), target,
                                      lambda _, p, gt: [(p - gt).abs().mean()], args)
                stats = train.after_epoch(model, args, 1)
                self.assertTrue(torch.isfinite(loss))
                for out in (model.beta_table, model.color_head[-1].weight, model.contrast_head[-1].weight):
                    self.assertTrue(torch.isfinite(out.grad).all())
                    self.assertGreater(out.grad.abs().sum().item(), 0.)
                self.assertEqual(model.beta_out.bias.grad is not None, scheme == 'hybrid')
                self.assertEqual(stats['loss_gray'] > 0, scheme != 'pixel')
                self.assertEqual(stats['pair_valid_fraction'] > 0, scheme == 'multi')
                self.assertEqual(stats['loss_pair'] > 0, scheme == 'multi')
                with torch.no_grad():
                    fields = model.input_features(x)
                    state = model.estimate(*fields).state
                    torch.testing.assert_close(model(x), model.decode_color(state, fields[2]))

    def test_invalid_config(self):
        for override in ({'intensity_order': 1.}, {'gray_weight': -1.}, {'pair_weight': float('nan')},
                         {'beta_mode': 'shared'}, {'scheme': 'unsupported'}):
            with self.assertRaises(ValueError):
                bg_beta.configure(bg_beta.BetaCIDNet(), {**vars(settings('gray')), **override})
