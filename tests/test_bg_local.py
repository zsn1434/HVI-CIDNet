import argparse
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import ay, bg, bg_coarse_fine, bg_local, bg_local_analysis
from experiments.runner import Objective


class LocalBasisTest(unittest.TestCase):
    def test_unprojected_direction_matches_change_of_beta(self):
        rgb = torch.rand(2, 3, 10, 8, dtype=torch.float64) * .9 + .05
        m = bg_local.LocalCIDNet()
        lo = m.target_intensity(rgb, 0.25)
        hi = m.target_intensity(rgb, 0.75)
        _, color = bg_local.local_basis(rgb, lo, m.intensity_order, orthogonal=False)
        torch.testing.assert_close(color, bg_local.remove_block_mean(2 * (hi.log() - lo.log())))

    def test_projection_removes_the_row_contrast_but_keeps_colour(self):
        # At these intensities, projection onto centred log I subtracts each row's mean.
        rgb = torch.tensor([[[[1., 0.], [0., 0.25]],
                             [[0., 1.], [0., 0.25]],
                             [[0., 0.], [0.25, 0.25]]]])
        intensity = rgb.amax(1, keepdim=True)
        for order in (1., 2.):
            with self.subTest(order=order):
                light, colour = bg_local.local_basis(rgb, intensity, order)
                x = math.log(0.299 / 0.587) / (2 * order)
                y = math.log(0.114) / (2 * order)
                expected_light = torch.tensor([[[[1., 1.], [-1., -1.]]]]) * math.log(2.)
                torch.testing.assert_close(light, expected_light)
                torch.testing.assert_close(colour, torch.tensor([[[[x, -x], [y, -y]]]]))

    def test_bases_follow_supplied_intensity_and_are_orthogonal_in_each_block(self):
        generator = torch.Generator().manual_seed(23)
        rgb = 0.1 + 0.8 * torch.rand(2, 3, 4, 6, generator=generator)
        intensity = rgb.mean(1, keepdim=True)
        light, colour = bg_local.local_basis(rgb, intensity, 2.)
        centred = intensity.log() - F.interpolate(F.avg_pool2d(intensity.log(), 2), scale_factor=2)
        torch.testing.assert_close(light, centred)
        self.assertEqual(colour.shape, intensity.shape)
        for field in (light, colour, light * colour):
            means = F.avg_pool2d(field, 2)
            torch.testing.assert_close(means, torch.zeros_like(means), atol=1e-5, rtol=0.)

    def test_black_grey_and_equal_intensity_blocks_have_finite_gradients(self):
        grey = torch.tensor([[[0.1, 0.2], [0.3, 0.4]]]).expand(3, -1, -1)
        colours = torch.tensor([[[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]], [[0., 0.], [0., 0.]]])
        rgb = torch.stack((torch.zeros_like(grey), grey, colours)).requires_grad_()
        light, colour = bg_local.local_basis(rgb, rgb.amax(1, keepdim=True), 2.)
        torch.testing.assert_close(light[[0, 2]], torch.zeros_like(light[[0, 2]]))
        torch.testing.assert_close(colour[:2], torch.zeros_like(colour[:2]))
        self.assertGreater(colour[2].abs().sum().item(), 0.)
        (light.square() + colour.square()).mean().backward()
        self.assertTrue(rgb.grad.isfinite().all())

    def test_redistribution_is_local_and_preserves_clamped_block_means(self):
        prior = torch.tensor([[[[0.1, 0.2, -0.3, 0.],
                                [0.3, 0.4, 0.2, 0.6]]]], requires_grad=True)
        scores = torch.tensor([[[[math.log(2.), 0., -4., -4.],
                                 [0., 0., -4., -4.]]]], requires_grad=True)
        actual = bg_local.redistribute(prior, scores)
        positive = prior.clamp_min(1e-6)
        expected = torch.tensor([[[[2., 2.], [3., 4.]]]]) / 11
        torch.testing.assert_close(actual[..., :2], expected)
        torch.testing.assert_close(actual[..., 2:], positive[..., 2:], atol=1e-8, rtol=1e-5)
        torch.testing.assert_close(F.avg_pool2d(actual, 2), F.avg_pool2d(positive, 2))
        actual[..., 0, 0].backward()
        for grad in (prior.grad, scores.grad):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad[..., :2].abs().sum().item(), 0.)
            torch.testing.assert_close(grad[..., 2:], torch.zeros_like(grad[..., 2:]))


class LocalModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.rgb = torch.rand(2, 3, 24, 32)
        self.model = bg_local.LocalCIDNet()

    def test_last_exchange_is_used_once_and_no_observations_remain(self):
        m = self.model.eval()
        self.assertFalse(hasattr(m, 'affinity'))
        captured = []
        handle = m.I_LCA6.ffn.register_forward_hook(lambda _, args, out: captured.append(out))
        self.addCleanup(handle.remove)
        with (torch.inference_mode(),
              patch.object(bg, 'complementary_views', side_effect=AssertionError),
              patch.object(bg, 'diffuse', side_effect=AssertionError),
              patch.object(m.color_head, 'forward', wraps=m.color_head.forward) as color):
            est = m.estimate(*m.input_features(self.rgb))
            self.assertEqual(len(captured), 1)
            self.assertIs(color.call_args.args[0], captured[0])
            self.assertEqual(est.a.shape, (2, 1, 12, 16))
            self.assertEqual(est.b.shape, est.a.shape)
            self.assertEqual(est.a.abs().max().item() + est.b.abs().max().item(), 0.)
            torch.testing.assert_close(est.state[:, 2:], est.prior.clamp_min(bg_local.FLOOR))

    def test_modes_change_only_the_selected_paths(self):
        m = self.model.eval()
        torch.nn.init.normal_(m.color_head[-1].weight, std=0.15)
        torch.nn.init.normal_(m.contrast_head[-1].weight, std=0.15)
        with torch.inference_mode():
            features = m.input_features(self.rgb)
            joint = m.estimate(*features)
            torch.testing.assert_close(m(self.rgb), m.decode_color(joint.state, features[2]))
            torch.testing.assert_close(m.forward_with_beta(self.rgb, features[2]), m(self.rgb))
            self.assertGreater((joint.state[:, 2:] - joint.prior.clamp_min(bg_local.FLOOR)).abs().max().item(), 0.)
            for mode in ('contrast-only', 'color-only', 'off'):
                m.local_mode = mode
                est = m.estimate(*features)
                torch.testing.assert_close(est.a, joint.a if mode == 'contrast-only' else torch.zeros_like(joint.a))
                torch.testing.assert_close(est.b, joint.b if mode == 'color-only' else torch.zeros_like(joint.b))
                torch.testing.assert_close(est.prior, joint.prior)
                torch.testing.assert_close(est.state[:, :2], joint.state[:, :2])
                torch.testing.assert_close(F.avg_pool2d(est.state[:, 2:], 2),
                                           F.avg_pool2d(joint.prior.clamp_min(bg_local.FLOOR), 2))
            m.local_mode = 'joint'
            for source in ('hvi', 'intensity'):
                m.b_source = source
                alt = m.estimate(*features)
                torch.testing.assert_close(alt.a, joint.a)
                self.assertFalse(torch.allclose(alt.b, joint.b))

    def test_split_checkpoint_reuses_draft_coarse_and_chroma(self):
        old = bg_coarse_fine.CoarseFineCIDNet().eval()
        old.ablation = 'no_observations'
        for head in (old.coarse, old.coarse_guide, old.fine, old.fine_guide):
            torch.nn.init.normal_(head[-1].weight, std=0.05)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'split.pt'
            torch.save({'variant': 'bg_coarse_fine', 'model': old.state_dict()}, path)
            bg_local.initialize_from_bg(self.model, argparse.Namespace(init_bg=path))
        with torch.inference_mode():
            hvi, stem, beta, rgb = old.input_features(self.rgb)
            split = old.restore_coarse_fine(*old.encode_stages(hvi, stem, skip_guide=(rgb, beta)))
            local = self.model.estimate(*self.model.input_features(self.rgb))
            torch.testing.assert_close(local.draft, hvi[:, 2:] + split.proposal[:, 2:])
            torch.testing.assert_close(local.coarse, split.coarse)
            torch.testing.assert_close(local.prior, local.draft + split.coarse_full)
            torch.testing.assert_close(local.state[:, :2], split.state[:, :2])

    def test_training_reaches_both_heads_and_coordinate(self):
        parser = argparse.ArgumentParser()
        bg_local.options(parser)
        args = parser.parse_args(['--preclamp-i-weight', '0.1'])
        m = self.model
        bg_local.configure(m, vars(args))
        objective = Objective(0., ssim_weight=0., edge_weight=0.)
        self.rgb[:, :, :4, :4] = 0.
        loss = bg_local.backward(m, self.rgb, ay.thumbnail(self.rgb), torch.rand_like(self.rgb), objective, args)
        self.assertTrue(torch.isfinite(loss))
        for p in (m.contrast_head[-1].weight, m.color_head[-1].weight, m.I_LCA6.ffn.kv.weight,
                  m.coarse[-1].weight, m.fine[-1].weight, m.beta_out.weight):
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.abs().max().item(), 0.)

    def test_diagnostics_distinguish_block_seams_and_crop_padding(self):
        edge = torch.tensor([0., 0., 1., 1.]).expand(1, 4, 4)
        blank = torch.zeros_like(edge)
        self.assertEqual(bg_local_analysis.edge_mae(edge, blank, True), 0.)
        self.assertEqual(bg_local_analysis.edge_mae(edge, blank, False), 127.5)
        x = self.rgb[:1, :, :17, :23]
        self.model.local_mode = 'contrast-only'
        torch.nn.init.constant_(self.model.contrast_head[-1].bias, 0.3)
        report = bg_local_analysis.analyze_image(self.model.eval(), x, x)
        self.assertEqual(report['b_abs'], 0.)
        self.assertEqual(report['model_rgb_mae'], report['a_rgb_mae'])
        self.assertEqual(report['off_rgb_mae'], report['b_rgb_mae'])
        self.assertLess(report['max_mean_drift'], 1e-6)


if __name__ == '__main__':
    unittest.main()
