import unittest

import torch
from torch.nn import functional as F

from experiments.bg_exposure import ExposureCIDNet
from experiments.bg_regional import RegionalExposureCIDNet, regional_shift


class RegionalExposureTest(unittest.TestCase):
    def test_region_update_respects_edges_and_preserves_local_contrast(self):
        guidance = torch.tensor([[[[0., 1.]]]]).repeat_interleave(4, -1).repeat_interleave(4, -2)
        correction = guidance + torch.tensor([0.01, 0.02, -0.02, -0.01]).repeat(2)
        vertical = torch.empty(1, 1, 0, 2)
        blocked = regional_shift(correction, (torch.zeros(1, 1, 1, 1), vertical), 0.25)
        torch.testing.assert_close(blocked, torch.zeros_like(blocked))

        shift = regional_shift(correction, (torch.ones(1, 1, 1, 1), vertical), 0.25)
        torch.testing.assert_close(F.avg_pool2d(shift, 4), torch.tensor([[[[0.06, -0.06]]]]))
        adjusted = correction + shift
        for columns in (slice(0, 4), slice(4, 8)):
            torch.testing.assert_close(adjusted[..., columns].diff(), correction[..., columns].diff())

    def test_zero_strength_matches_exposure_and_regional_update_only_changes_i(self):
        baseline = ExposureCIDNet().eval()
        model = RegionalExposureCIDNet().eval()
        with torch.no_grad():
            baseline.coarse[-1].weight.normal_(std=0.01)
            baseline.fine[-1].weight.normal_(std=0.01)
            model.load_state_dict(baseline.state_dict())
            low = torch.rand(1, 3, 24, 32) * 0.15
            model.regional_strength = 0.
            expected = baseline(low)
            torch.testing.assert_close(model(low), expected, rtol=0., atol=0.)

            hvi, stem, beta, rgb = model.input_features(low)
            stages = model.encode_stages(hvi, stem, skip_guide=(rgb, beta))
            before = model.restoration_state(*stages)
            model.regional_strength = 0.25
            after = model.restoration_state(*stages)
            torch.testing.assert_close(before[:, :2], after[:, :2], rtol=0., atol=0.)
            shift = after[:, 2:3] - before[:, 2:3]
            self.assertGreater(shift.abs().max().item(), 0.)
            torch.testing.assert_close(shift, F.interpolate(F.avg_pool2d(shift, 4), scale_factor=4))
