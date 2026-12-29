"""Check all light priors with the same BG initialization, including two-step gradients."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_light_prior as bg
from experiments.bg_light_cues import (
    LightPrior, boundary_channels, contrast_pairs, hue_channels, lab_lightness,
)
from experiments.bg_light_fixed import gray_map
from experiments.bg_relation import RelationCIDNet
from net.CIDNet import CIDNet


def sample():
    x = torch.rand(2, 3, 16, 24, generator=torch.Generator().manual_seed(7)) * .25
    x[:, :, :2] = 0.
    x[:, :, 2:4] = .1
    return x


def reconstruction(model, output, target):
    return F.l1_loss(output, target), output.new_zeros(())


class CueTest(unittest.TestCase):
    def test_hue_ignores_global_gain_and_is_safe_at_black(self):
        x = torch.tensor([[16., 8., 8.], [8., 16., 8.], [8., 8., 16.], [8.] * 3, [0.] * 3])
        x = x[:, :, None, None] / 255.
        cue = hue_channels(x)
        torch.testing.assert_close(cue, hue_channels(2 * x))
        torch.testing.assert_close(cue[:3, :3, 0, 0], torch.eye(3))
        torch.testing.assert_close(cue[:3, 3, 0, 0], torch.full((3,), .5))
        self.assertFalse(cue[3:].any())

    def test_boundary_sees_colour_at_equal_peak_without_wrap(self):
        rgb = torch.zeros(1, 3, 8, 12)
        rgb[:, 0, :, :6] = .3
        rgb[:, 1, :, 6:] = .3
        cue = boundary_channels(rgb)
        self.assertEqual(cue.shape, (1, 9, 8, 12))
        self.assertFalse(cue[:, 1:3].any())
        torch.testing.assert_close(cue[0, 3:6, 0, 5], torch.tensor([-1., 1., 0.]))
        self.assertFalse(cue[:, 3:, :, -1].any())
        self.assertFalse(cue[:, 6:].any())
        dx, dy = contrast_pairs(lab_lightness(rgb), 1, .04)
        self.assertTrue((dx[..., 5] > 0).all())
        self.assertFalse(dy.any())

    def test_dark_and_achromatic_labels(self):
        rgb = torch.tensor([0., .5, 1.])[None, None, None, :].expand(1, 3, 1, 3)
        torch.testing.assert_close(lab_lightness(rgb).flatten(), torch.tensor([0., .53389, 1.]),
                                   atol=1e-5, rtol=0)
        for kind in ('hue', 'boundary'):
            prior = LightPrior(kind)
            black = torch.zeros(1, 3, 8, 8)
            target = torch.ones_like(black, requires_grad=True)
            value = prior.auxiliary_loss(prior(black), black, target)
            self.assertTrue(torch.isfinite(value))
            value.backward()
            self.assertIsNone(target.grad)


class LightPriorTest(unittest.TestCase):
    def setUp(self):
        self.low = sample()
        self.gt = self.low.sqrt()

    @torch.no_grad()
    def test_controls_exactly_match_additive_models(self):
        for group, baseline in bg.BASELINES.items():
            torch.manual_seed(10)
            reference = RelationCIDNet(baseline)
            torch.manual_seed(10)
            model = bg.LightPriorCIDNet(group)
            self.assertEqual(set(reference.state_dict()), set(model.state_dict()))
            torch.testing.assert_close(model(self.low), reference(self.low), rtol=0, atol=0)

    @torch.no_grad()
    def test_i2_hue_changes_coordinate_but_preserves_hue_features(self):
        torch.manual_seed(21)
        original = bg.LightPriorCIDNet('hue_residual')
        torch.manual_seed(21)
        model = bg.LightPriorCIDNet('i2_hue_residual')
        (hvi_max, _, _, _), hue_max = original.with_prior(self.low)
        (hvi, _, _, _), hue = model.with_prior(self.low)
        self.assertEqual(model.injection, 'residual')
        torch.testing.assert_close(hue, hue_max, rtol=0, atol=0)
        r, g, b = self.low.split(1, dim=1)
        i2 = (.299 * r.square() + .587 * g.square() + .114 * b.square()).sqrt()
        peak = self.low.amax(dim=1, keepdim=True)
        torch.testing.assert_close(hvi_max[:, 2:], peak)
        torch.testing.assert_close(hvi[:, 2:], i2)
        ratio = model.radius(i2) / model.radius(peak)
        torch.testing.assert_close(hvi[:, :2], hvi_max[:, :2] * ratio)
        torch.testing.assert_close(model.decode_color(hvi, None), self.low, atol=1e-6, rtol=0)

    def test_all_combinations_start_at_their_base_and_learn_from_rgb(self):
        references = {}
        for base in ('max_base', 'i2_base'):
            torch.manual_seed(21)
            baseline = bg.LightPriorCIDNet(base)
            with torch.no_grad():
                original, stem, _, _ = baseline.input_features(self.low)
                references[base] = original, stem, baseline(self.low)
        self.assertEqual(len(bg.GROUPS), 16)
        for group in bg.GROUPS:
            if group in bg.BASELINES:
                continue
            with self.subTest(group=group):
                base = 'i2_base' if group == 'i2_hue_residual' else 'max_base'
                original, stem, expected = references[base]
                torch.manual_seed(21)
                net = bg.LightPriorCIDNet(group)
                with torch.no_grad():
                    (hvi, actual, _, _), prior = net.with_prior(self.low)
                    self.assertEqual(prior.shape, (2, 8, 16, 24))
                    self.assertEqual(net.IE_block0[1].in_channels, 9 if group.endswith('concat') else 1)
                    torch.testing.assert_close(hvi, original, rtol=0, atol=0)
                    torch.testing.assert_close(actual, stem)
                    torch.testing.assert_close(net(self.low), expected, rtol=1e-4, atol=1e-5)
                # Zero-initialized fusion receives the first gradient. The encoder
                # must receive a reconstruction gradient on the second step, even
                # with no auxiliary supervision and an otherwise frozen backbone.
                for name, param in net.named_parameters():
                    param.requires_grad_(name.startswith(('prior.', 'fusion.', 'IE_block0.')))
                optim = torch.optim.Adam(net.parameters(), lr=1e-4)
                for _ in range(2):
                    optim.zero_grad(set_to_none=True)
                    loss = bg.backward(net, self.low, self.gt, reconstruction, SimpleNamespace(prior_weight=0.))
                    self.assertTrue(torch.isfinite(loss))
                    optim.step()
                grad = net.prior.encoder[0].weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0.)
                if net.prior.readout is not None:
                    self.assertIsNone(net.prior.readout.weight.grad)
                torch.testing.assert_close(net.input_features(self.low)[0], original, rtol=0, atol=0)
                self.assertFalse(net.epoch_stats)

    def test_only_hue_and_boundary_use_training_labels(self):
        for group in ('hue_residual', 'i2_hue_residual', 'boundary_residual', 'adapt_residual', 'gray_residual'):
            model = bg.LightPriorCIDNet(group)
            args = SimpleNamespace(prior_weight=.01)
            loss = bg.backward(model, self.low, self.gt, reconstruction, args)
            self.assertTrue(torch.isfinite(loss))
            stats = bg.after_epoch(model, args, 1)
            if group in ('hue_residual', 'i2_hue_residual', 'boundary_residual'):
                self.assertGreater(stats['prior_loss'], 0.)
                self.assertGreater(model.prior.readout.weight.grad.abs().sum().item(), 0.)
                # Inference on a low image has no target or auxiliary readout.
                with patch.object(model.prior.readout, 'forward', side_effect=AssertionError):
                    self.assertTrue(torch.isfinite(model(self.low)).all())
            else:
                self.assertFalse(stats)
                self.assertIsNone(model.prior.readout)
            self.assertFalse(model.epoch_stats)

    def test_gray_data_worker_and_model_paths_agree(self):
        model = bg.LightPriorCIDNet('gray_concat')
        raw = gray_map(self.low)
        _, p = model.with_prior(self.low)
        with patch('experiments.bg_light_cues.gray_map', side_effect=AssertionError):
            _, cached = model.with_prior(self.low, raw)
            torch.testing.assert_close(p, cached)
            bg.backward(model, self.low, raw, self.gt, reconstruction, SimpleNamespace(prior_weight=.01))

    def test_concat_accepts_plain_cidnet_init_but_requires_strict_checkpoint(self):
        net = bg.LightPriorCIDNet('hue_concat')
        original = CIDNet().state_dict()
        net.load_state_dict(original, strict=False)
        w = net.IE_block0[1].weight
        torch.testing.assert_close(w[:, :1], original['IE_block0.1.weight'])
        self.assertFalse(w[:, 1:].any())
        with self.assertRaises(RuntimeError):
            net.load_state_dict(original, strict=True)
        with self.assertRaises(ValueError):
            bg.LightPriorCIDNet('bad_group')

    def test_invalid_loss_configuration(self):
        net = bg.LightPriorCIDNet('adapt_replace')
        args = SimpleNamespace(command='train', l1_weight=1, ssim_weight=0, edge_weight=0, perceptual_weight=0)
        for w in (-1., float('nan'), float('inf')):
            args.prior_weight = w
            with self.assertRaisesRegex(ValueError, 'prior-weight'):
                bg.setup_run(net, args, vars(args), None)
        args.prior_weight, args.l1_weight = .01, 0
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            bg.setup_run(net, args, vars(args), None)


if __name__ == '__main__':
    unittest.main()
