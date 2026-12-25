import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_unified as bg, runner


class UnifiedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.rgb = torch.rand(2, 3, 16, 24)
        self.rgb[0, :, :2] = 0.
        self.rgb[1, :, :2] = 0.25

    def test_both_coordinates_roundtrip_and_use_the_corresponding_radius(self):
        for group in bg.GROUPS:
            with self.subTest(group=group):
                model = bg.UnifiedCIDNet(group)
                hvi, _, _ = model.input_features(self.rgb)
                r, g, b = self.rgb.split(1, dim=1)
                peak = self.rgb.amax(1, keepdim=True)
                rms = (.299 * r.square() + .587 * g.square() + .114 * b.square()).sqrt()
                intensity = peak if group.startswith('max_') else rms
                torch.testing.assert_close(hvi[:, 2:], intensity)
                saturation = (peak - self.rgb.amin(1, keepdim=True)) / (peak + 1.e-8)
                torch.testing.assert_close(torch.linalg.vector_norm(hvi[:, :2], dim=1, keepdim=True),
                                           model.radius(intensity) * saturation)
                torch.testing.assert_close(model.decode_color(hvi, None), self.rgb)
                self.assertFalse(any(k.startswith('beta') for k in model.state_dict()))

    def test_no_correction_has_no_heads_and_zero_init_matches_it(self):
        for plain, corrected in [('max_only', 'max_corrected'), ('i2_only', 'unified'),
                                 ('i2_only', 'i2_additive')]:
            with self.subTest(group=corrected), torch.no_grad():
                torch.manual_seed(77)
                basic = bg.UnifiedCIDNet(plain)
                torch.manual_seed(77)
                model = bg.UnifiedCIDNet(corrected)
                for head in ('coarse', 'coarse_guide', 'fine'):
                    self.assertFalse(hasattr(basic, head))
                    self.assertTrue(hasattr(model, head))
                hvi, stem, _ = basic.input_features(self.rgb)
                _, *features = basic.encode_stages(hvi, stem)
                direct = basic.decode_color(hvi + basic.proposal(*features), None)
                torch.testing.assert_close(basic(self.rgb), direct)
                torch.testing.assert_close(model(self.rgb), direct)

    def test_transport_preserves_rgb_ratios_and_additive_is_separate(self):
        # Only change intensity. The two extended models have identical parameters.
        rgb = self.rgb.clamp_min(.15) * .45
        model = bg.UnifiedCIDNet('unified')
        hvi = model.encode_color(rgb, None)
        with torch.no_grad():
            model.coarse[-1].bias[2] = .1
        additive = bg.UnifiedCIDNet('i2_additive')
        additive.load_state_dict(model.state_dict())
        transported = model.correct(hvi, torch.zeros_like(hvi))
        plain = additive.correct(hvi, torch.zeros_like(hvi))
        torch.testing.assert_close(plain[:, :2], hvi[:, :2])
        torch.testing.assert_close(transported[:, 2:], plain[:, 2:])
        expected = rgb * ((hvi[:, 2:] + .1) / hvi[:, 2:])
        torch.testing.assert_close(model.decode_color(transported, None), expected)
        self.assertGreater((additive.decode_color(plain, None) - expected).abs().max().item(), .001)

    def test_transport_handles_black_invalid_drafts_and_differentiation(self):
        model = bg.UnifiedCIDNet()
        with torch.no_grad():
            model.trans.density_k.fill_(.8)
        draft = torch.tensor([[[[-.4, 0., 1.e-7, bg.DARK_FLOOR, .1, 1.3]]]], requires_grad=True)
        corrected = torch.full_like(draft, .7, requires_grad=True)
        hv = torch.ones(1, 2, 1, 6, requires_grad=True)
        torch.testing.assert_close(model.transport_chroma(hv, draft, draft), hv)
        ref = model.transport_chroma(hv, draft, corrected)
        torch.testing.assert_close(ref[..., :2], hv[..., :2])
        self.assertLessEqual(ref.max().item(), bg.MAX_GAIN)
        ref.mean().backward()
        for var in (hv, draft, corrected, model.trans.density_k):
            self.assertTrue(torch.isfinite(var.grad).all())
            self.assertGreater(var.grad.abs().max().item(), 0.)

    def test_coarse_block_means_and_order_of_color_residuals(self):
        model = bg.UnifiedCIDNet()
        with torch.no_grad():
            model.coarse[-1].bias.copy_(torch.tensor([.1, -.04, .12]))
            model.coarse_guide[-1].weight.normal_(std=.12)
            model.fine[-1].bias.copy_(torch.tensor([-.07, .05]))
        hvi = model.encode_color(self.rgb, None)
        proposal = torch.randn_like(hvi) * .02
        draft = hvi + proposal
        pooled = F.avg_pool2d(torch.cat((hvi, proposal), dim=1), 2)
        coarse_delta = .12 + model.coarse_guide(pooled)
        state = model.correct(hvi, proposal)
        torch.testing.assert_close(F.avg_pool2d(state[:, 2:] - draft[:, 2:], 2), coarse_delta)
        ref = model.transport_chroma(draft[:, :2], draft[:, 2:], state[:, 2:])
        torch.testing.assert_close(state[:, :2], ref + torch.tensor([.03, .01])[None, :, None, None])

    def test_training_reaches_the_expected_heads(self):
        objective = runner.Objective(0., ssim_weight=0., edge_weight=0.)
        for group in bg.GROUPS:
            with self.subTest(group=group):
                model = bg.UnifiedCIDNet(group)
                loss = runner.standard_backward(model, self.rgb, torch.rand_like(self.rgb), objective, None)
                self.assertTrue(loss.isfinite())
                weights = [model.ID_block0[-1].weight, model.HVD_block0[-1].weight, model.trans.density_k]
                if group not in ('max_only', 'i2_only'):
                    weights.extend(head[-1].weight for head in (model.coarse, model.coarse_guide, model.fine))
                for weight in weights:
                    self.assertTrue(weight.grad.isfinite().all())
                    self.assertGreater(weight.grad.abs().max().item(), 0.)

    def test_real_cannot_silently_disable_all_losses(self):
        args = SimpleNamespace(command='train', l1_weight=0., ssim_weight=0.,
                               edge_weight=0., perceptual_weight=0.)
        with self.assertRaisesRegex(ValueError, 'reconstruction loss'):
            bg.setup_run(bg.UnifiedCIDNet(), args, {}, None)

    def test_eval_recovers_group_and_rejects_incompatible_same_shape_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'best.pt'
            model = bg.UnifiedCIDNet('i2_additive')
            torch.save(dict(model=model.state_dict(), variant=bg.VARIANT, config={'group': model.group}), path)
            argv = ['bg_unified', 'eval', '--checkpoint', str(path), '--val-dir', tmp, '--device', 'cpu']

            def run(args):
                with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()):
                    runner.main(bg.VARIANT, bg.UnifiedCIDNet, runner.standard_backward, bg.options,
                                model_keys=('group',), setup_run=bg.setup_run)

            with patch.object(runner, 'Pairs'), patch.object(runner, 'evaluate', return_value={}) as evaluate:
                run(argv)
                self.assertEqual(evaluate.call_args.args[0].group, 'i2_additive')
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    run(argv + ['--group', 'unified'])
                evaluate.assert_called_once()


if __name__ == '__main__':
    unittest.main()
