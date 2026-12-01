import unittest

import torch

from experiments.ay import AdaptiveCoordinateCIDNet
from experiments.be import CoordinateBackboneCIDNet, color_update, fit_rgb, intensity, scale_context
from experiments.runner import padded_input


class CoordinateBackboneTest(unittest.TestCase):
    def test_pooling_gap_has_local_and_accumulated_components(self):
        rgb = torch.zeros(1, 3, 4, 4)
        rgb[:, 0, :, ::2] = 0.4
        rgb[:, 1, :, 1::2] = 0.4
        for beta in (0., 0.3, 1.):
            level = intensity(rgb, beta)
            half, mean_half, cues_half = scale_context(rgb, level, beta)
            _, _, cues_quarter = scale_context(half, mean_half, beta)
            expected = torch.full_like(cues_half[:, 1:], (1 - beta) * 0.2)
            torch.testing.assert_close(cues_half[:, 1:], expected)
            torch.testing.assert_close(cues_quarter[:, 1], torch.zeros(1, 1, 1))
            torch.testing.assert_close(cues_quarter[:, 2], expected[:, 0, :1, :1])

        gray = torch.linspace(0, 1, 16).reshape(1, 1, 4, 4).expand(-1, 3, -1, -1)
        _, _, gray_cues = scale_context(gray, intensity(gray, 0.3), 0.3)
        torch.testing.assert_close(gray_cues[:, 1:], torch.zeros_like(gray_cues[:, 1:]))

    def test_update_preserves_intensity_even_if_peak_channel_changes(self):
        rgb = torch.tensor([0.7, 0.6, 0.1]).view(1, 3, 1, 1)
        candidate = torch.tensor([-0.1, 0.12, -0.3]).view(1, 3, 1, 1)
        for beta in (0., 0.3, 1.):
            chroma, suggested = color_update(rgb, candidate, beta)
            torch.testing.assert_close(chroma + suggested, candidate)
            torch.testing.assert_close(intensity(rgb + chroma, beta), intensity(rgb, beta))
            bounded = fit_rgb(rgb + chroma, beta)
            self.assertTrue(bounded.ge(0).all() and bounded.le(1).all())
            torch.testing.assert_close(intensity(bounded, beta), intensity(rgb, beta))
            torch.testing.assert_close(fit_rgb(rgb, beta), rgb, rtol=0, atol=0)
            for shift in (-2., 2.):
                desired = rgb + chroma + shift
                torch.testing.assert_close(intensity(fit_rgb(desired, beta), beta),
                                           intensity(desired, beta).clamp(0, 1))

    def test_ay_control_and_gradients_through_both_scales(self):
        torch.manual_seed(42)
        model = CoordinateBackboneCIDNet()
        baseline = AdaptiveCoordinateCIDNet()
        model.load_state_dict(baseline.state_dict(), strict=False)
        self.assertLess(sum(p.numel() for p in model.parameters()), 2_617_563)
        rgb = padded_input(torch.rand(1, 3, 31, 37))
        for gated, gated2, alpha in ((False, False, 1.), (False, True, 0.8), (True, False, 1.)):
            for transform in (model.trans, baseline.trans):
                transform.gated, transform.gated2, transform.alpha = gated, gated2, alpha
            model.downsample_mode = model.exchange_mode = 'legacy'
            with torch.no_grad():
                torch.testing.assert_close(model(rgb), baseline(rgb), rtol=0, atol=0)

        model.downsample_mode = 'coordinate'
        model.exchange_mode = 'analytic'
        model(rgb).mean().backward()
        for weight in (model.beta_out.weight, model.HVE_block1.guide[-1].weight,
                       model.IE_block2.guide[-1].weight, model.quarter_exchange.color[-1].weight,
                       model.half_exchange.exposure[-1].weight):
            self.assertTrue(weight.grad.isfinite().all())
            self.assertGreater(weight.grad.abs().sum().item(), 0.)

        cues = torch.ones(1, 3, 4, 4)
        model.gap_feedback = False
        torch.testing.assert_close(model.exchange_cues(cues)[:, 1:], torch.zeros_like(cues[:, 1:]))
        torch.testing.assert_close(model.exchange_cues(cues)[:, :1], cues[:, :1])
