import unittest
from unittest.mock import patch

import torch

from experiments import bg_exposure_symmetric


class SymmetricExposureTest(unittest.TestCase):
    def test_no_observations_uses_standard_backbone_and_bilinear_coarse(self):
        model = bg_exposure_symmetric.SymmetricExposureCIDNet().eval()
        model.ablation = 'no_observations'
        low = torch.rand(1, 3, 24, 32) * 0.2
        with (torch.inference_mode(),
              patch.object(model, 'half_evidence', side_effect=AssertionError),
              patch.object(model.affinity, 'forward', side_effect=AssertionError),
              patch.object(bg_exposure_symmetric, 'update_streams', side_effect=AssertionError),
              patch('experiments.bg_exposure.guided_upsample', side_effect=AssertionError),
              patch.object(model.coarse, 'forward', wraps=model.coarse.forward) as coarse,
              patch.object(model.fine, 'forward', wraps=model.fine.forward) as fine):
            self.assertEqual(model(low).shape, low.shape)
            coarse.assert_called_once()
            fine.assert_called_once()

    def test_no_beta_uses_the_native_hvi_path(self):
        model = bg_exposure_symmetric.SymmetricExposureCIDNet().eval()
        bg_exposure_symmetric.configure(model, {'ablation': 'no_beta', 'encoder_only': False,
                                               'affinity_weight': 0.01, 'affinity_temperature': 0.05})
        low = torch.rand(1, 3, 24, 32) * 0.2
        with (torch.inference_mode(),
              patch.object(model.beta_features, 'forward', side_effect=AssertionError),
              patch.object(model, 'rgb_ray', side_effect=AssertionError),
              patch.object(model.trans, 'PHVIT', wraps=model.trans.PHVIT) as inverse):
            self.assertEqual(model(low).shape, low.shape)
            inverse.assert_called_once()

    def test_no_heads_adds_back_the_backbone_residual(self):
        model = bg_exposure_symmetric.SymmetricExposureCIDNet().eval()
        model.ablation = 'no_heads'
        low = torch.rand(1, 3, 24, 32) * 0.2
        with (torch.inference_mode(),
              patch.object(model.coarse, 'forward', side_effect=AssertionError),
              patch.object(model.fine, 'forward', side_effect=AssertionError),
              patch('experiments.bg_exposure.guided_upsample', side_effect=AssertionError)):
            hvi, stem, beta, rgb = model.input_features(low)
            stages = model.encode_stages(hvi, stem, skip_guide=(rgb, beta))
            state, proposal = model.restore_with_proposal(*stages)
            torch.testing.assert_close(state, hvi + proposal, atol=0., rtol=0.)

    def test_encoder_and_decoder_reuse_the_same_weights_at_each_scale(self):
        model = bg_exposure_symmetric.SymmetricExposureCIDNet().eval()
        low = torch.rand(1, 3, 24, 32) * 0.2 + 0.05
        with (torch.inference_mode(),
              patch.object(model.affinity, 'forward', wraps=model.affinity.forward) as affinity,
              patch.object(bg_exposure_symmetric, 'update_streams',
                           wraps=bg_exposure_symmetric.update_streams) as updates):
            output = model(low)
            self.assertEqual(output.shape, low.shape)
            self.assertTrue(output.isfinite().all())
            affinity.assert_called_once()
            self.assertEqual(updates.call_count, 4)
            half_enc, quarter_enc, quarter_dec, half_dec = [call.args for call in updates.call_args_list]
            self.assertIs(half_enc[2], half_dec[2])
            self.assertIs(quarter_enc[2], quarter_dec[2])
            self.assertEqual(half_enc[0].shape[-2:], (12, 16))
            self.assertEqual(quarter_enc[0].shape[-2:], (6, 8))
            self.assertEqual(quarter_dec[0].shape, quarter_enc[0].shape)
            self.assertEqual(half_dec[0].shape, half_enc[0].shape)

            updates.reset_mock()
            model.encoder_only = True
            self.assertEqual(model(low).shape, low.shape)
            self.assertEqual(updates.call_count, 2)
