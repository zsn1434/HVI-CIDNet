import unittest

import torch
import torch.nn.functional as F

from experiments import bg
from experiments.bg_exposure import ExposureCIDNet, guided_upsample


class ExposurePropagationTest(unittest.TestCase):
    def test_upsampling_matches_bilinear_with_unit_affinities(self):
        image = torch.randn(2, 1, 3, 5)
        edges = (torch.ones_like(image[..., :-1]), torch.ones_like(image[..., :-1, :]))
        expected = F.interpolate(image, scale_factor=2, mode='bilinear', align_corners=False)
        torch.testing.assert_close(guided_upsample(image, edges), expected)

    def test_upsampling_keeps_exposure_on_its_side_of_a_boundary(self):
        image = torch.tensor([[[[0.12, 0.01], [0.12, 0.01]]]])
        horizontal = torch.zeros_like(image[..., :-1])
        vertical = torch.ones_like(image[..., :-1, :])
        expected = image.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        torch.testing.assert_close(guided_upsample(image, (horizontal, vertical)), expected)
        torch.testing.assert_close(guided_upsample(image.transpose(-1, -2),
                                                  (vertical.transpose(-1, -2), horizontal.transpose(-1, -2))),
                                   expected.transpose(-1, -2))

    def test_model_uses_standard_skips_and_learns_both_scales(self):
        model = ExposureCIDNet()
        keys = model.load_state_dict(bg.AgreementCIDNet().state_dict(), strict=False)
        self.assertEqual({key.split('.')[0] for key in keys.unexpected_keys}, {'prior', 'skip_weight'})
        self.assertEqual({key.split('.')[0] for key in keys.missing_keys},
                         {'affinity', 'half_strength', 'quarter_strength', 'coarse_strength'})
        self.assertLess(sum(p.numel() for p in model.parameters()), 2_617_563)
        low = torch.rand(2, 3, 24, 32) * 0.4 + 0.05
        hvi, stem, beta, rgb = model.input_features(low)
        stages = model.encode_stages(hvi, stem, skip_guide=(rgb, beta))
        skip, (half, quarter) = stages[3]
        _, hv, light = model.half_encoder(hvi, stem)
        torch.testing.assert_close(skip, (hv, light))
        self.assertEqual([edge.shape for edge in half], [(2, 1, 12, 15), (2, 1, 11, 16)])
        self.assertEqual([edge.shape for edge in quarter], [(2, 1, 6, 7), (2, 1, 5, 8)])
        with torch.no_grad():
            # Simulate a trained coarse head so reconstruction reaches the upsampling weights.
            model.coarse[-1].weight.normal_(std=0.01)
        model.restoration_state(*stages).square().mean().backward()
        for scorer in (model.affinity.half_scores, model.affinity.quarter_scores):
            gradient = scorer.score[-1].weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.)
