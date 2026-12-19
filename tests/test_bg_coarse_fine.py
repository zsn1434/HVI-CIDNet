import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_brightness, bg_coarse_fine, bg_exposure, bg_exposure_symmetric


class CoarseFineTest(unittest.TestCase):
    def test_legacy_matches_brightness_model_with_nonzero_heads(self):
        baseline = bg_brightness.BrightnessCIDNet().eval()
        for head in (baseline.coarse, baseline.fine):
            torch.nn.init.normal_(head[-1].weight, std=0.1)
        model = bg_coarse_fine.CoarseFineCIDNet().eval()
        model.load_state_dict(baseline.state_dict(), strict=False)
        model.correction_mode = 'legacy'
        rgb = torch.rand(2, 3, 24, 32)
        with torch.inference_mode():
            torch.testing.assert_close(model(rgb), baseline(rgb), rtol=0., atol=0.)

    def test_split_preserves_the_coarse_block_mean(self):
        model = bg_coarse_fine.CoarseFineCIDNet().eval()
        for head in (model.coarse, model.fine, model.coarse_guide, model.fine_guide):
            torch.nn.init.normal_(head[-1].weight, std=0.1)
        rgb = torch.rand(2, 3, 24, 32)
        with torch.inference_mode():
            hvi, stem, beta, guide = model.input_features(rgb)
            stages = model.encode_stages(hvi, stem, skip_guide=(guide, beta))
            for space in ('additive', 'log'):
                model.residual_space = space
                estimate = model.restore_coarse_fine(*stages)
                torch.testing.assert_close(F.avg_pool2d(estimate.coarse_full, 2), estimate.coarse)
                torch.testing.assert_close(F.avg_pool2d(estimate.fine, 2), torch.zeros_like(estimate.coarse))
                self.assertGreater(estimate.fine.abs().max().item(), 0.)
                torch.testing.assert_close(F.avg_pool2d(estimate.coarse_full + estimate.fine, 2), estimate.coarse)

    def test_feature_propagation_can_be_disabled_with_guided_upsampling_retained(self):
        model = bg_coarse_fine.CoarseFineCIDNet().eval()
        model.propagate_features = False
        rgb = torch.rand(1, 3, 24, 32)
        with (torch.inference_mode(),
              patch.object(bg_exposure_symmetric, 'update_streams', side_effect=AssertionError),
              patch.object(bg_exposure, 'guided_upsample', wraps=bg_exposure.guided_upsample) as guided):
            self.assertEqual(model(rgb).shape, rgb.shape)
            guided.assert_called_once()

    def test_observation_free_ablation_does_not_compute_views(self):
        model = bg_coarse_fine.CoarseFineCIDNet().eval()
        model.ablation = 'no_observations'
        rgb = torch.rand(1, 3, 24, 32)
        with (torch.inference_mode(),
              patch.object(model, 'half_evidence', side_effect=AssertionError),
              patch.object(model.affinity, 'forward', side_effect=AssertionError),
              patch.object(bg_coarse_fine, 'detail_observations', side_effect=AssertionError)):
            self.assertEqual(model(rgb).shape, rgb.shape)

    def test_directional_observations_distinguish_flat_agreeing_and_conflicting_blocks(self):
        tiles = torch.tensor([[[0.1, 0.1], [0.1, 0.1]], [[0.1, 0.7], [0.1, 0.7]],
                              [[0.1, 0.7], [0.7, 0.1]]])[:, None].repeat(1, 1, 3, 3)
        disagreement = torch.zeros(3, 3, 3, 3)
        observations = bg_coarse_fine.detail_observations(tiles, disagreement)
        energy_x = observations[:, 4, 2, 2]
        agreement_x = observations[:, 5, 2, 2]
        torch.testing.assert_close(energy_x, torch.tensor([0., 0.36, 0.36]))
        torch.testing.assert_close(agreement_x, torch.tensor([0., 1., -1.]), atol=1e-5, rtol=0.)

    def test_regularized_log_gain_round_trip_is_safe_in_the_dark(self):
        draft = torch.tensor([-0.2, 0.0, 0.10, 0.40], requires_grad=True)
        target = torch.tensor([0.0, 0.02, 0.20, 0.80])
        log_gain = bg_coarse_fine.required_correction(draft, target, 'log').detach()
        restored = bg_coarse_fine.apply_correction(draft, log_gain, 'log')
        torch.testing.assert_close(restored, target)
        restored.sum().backward()
        self.assertTrue(draft.grad.isfinite().all())
        extreme = torch.tensor([100., -100., 0., 0.])
        bounded = bg_coarse_fine.apply_correction(draft.detach(), extreme, 'log')
        self.assertTrue(bounded.isfinite().all())
        torch.testing.assert_close(bounded[-2:], draft.detach()[-2:], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
