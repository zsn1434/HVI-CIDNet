"""Numerical checks for the color coordinates, step oracle, exposure curve and patch donors."""
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from experiments.af_wide import WideResidualCIDNet
from experiments.ay import AdaptiveCoordinateCIDNet
from experiments.ay_aw import OrderedCoordinateCIDNet
from experiments.az import StepCIDNet, before_epoch
from experiments.az_oracle import scores
from experiments.ba import ReprojectionCIDNet
from experiments.ba_curve import ExposureCurve
from experiments.bb import ReferenceColorCIDNet, shuffled_donors


class CoordinateAndFeedbackTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_coordinate_roundtrip_and_fixed_auxiliary_color(self):
        model = AdaptiveCoordinateCIDNet().double()
        rgb = torch.rand(3, 3, 8, 8, dtype=torch.double)
        rgb[:, :, 0] = 0
        rgb[:, :, 1] = 0.25
        rgb[:, :, 2, 0] = rgb.new_tensor([1, 0, 0])
        beta = rgb.new_tensor([0, 0.35, 1]).reshape(3, 1, 1, 1).requires_grad_()
        state = model.encode_color(rgb, beta)
        restored = model.decode_color(state, beta)
        torch.testing.assert_close(restored, rgb, rtol=1e-6, atol=1e-7)
        # Ensure all evaluated hue arguments, including gray and black, have finite gradients.
        restored.mean().backward()
        self.assertTrue(torch.isfinite(beta.grad).all())
        fixed = model.HVIT(rgb)
        with torch.no_grad():
            model.trans.density_k.fill_(0.9)
        torch.testing.assert_close(model.HVIT(rgb), fixed, rtol=0, atol=0)

    def test_full_image_beta_can_change_a_fixed_crop(self):
        model = AdaptiveCoordinateCIDNet()
        with torch.no_grad():
            for layer in (model.beta_features[0], model.beta_features[3], model.beta_out):
                layer.weight.fill_(0.02)
        self.assertLess(model.beta(torch.zeros(1, 3, 64, 64)).item(),
                        model.beta(torch.ones(1, 3, 64, 64)).item())

    def test_original_step_matches_af_and_freeze_unfreeze(self):
        base = WideResidualCIDNet()
        with torch.no_grad():
            base.fine[-1].weight.normal_(std=0.2)
        model = StepCIDNet()
        model.load_state_dict(base.state_dict(), strict=False)
        image = torch.rand(1, 3, 24, 40)
        before_epoch(model, SimpleNamespace(freeze_epochs=1), 1)
        model(image).mean().backward()
        self.assertIsNone(model.fine[-1].weight.grad)
        self.assertGreater(model.selector[-1].weight.grad.abs().sum().item(), 0.)
        before_epoch(model, SimpleNamespace(freeze_epochs=1), 2)
        self.assertTrue(model.fine[-1].weight.requires_grad)
        for m in (model, base):
            m.eval()
            m.trans.gated2, m.trans.alpha = True, 0.8
        torch.testing.assert_close(model(image), base(image), atol=0, rtol=0)

    def test_oracle_picks_distinct_steps_and_scores_partial_blocks_by_pixel(self):
        errors = torch.full((1, 4, 3, 5), 100.)
        errors[:, 0, :, :3] = 1.
        errors[:, 1, :, 3:] = 9.
        fixed, oracle = scores(errors, 3)
        expected = 10 * torch.log10(torch.tensor(255 ** 2 / ((9 + 6 * 9) / 15)))
        torch.testing.assert_close(oracle, expected)
        self.assertGreater(oracle.item(), fixed.max().item())

    def test_monotone_curve_and_reprojection_eval_gain(self):
        curve = ExposureCurve()
        knots = curve.knots(torch.rand(2, 3, 64, 64))
        self.assertTrue((knots[:, 1:] > knots[:, :-1]).all())
        levels = torch.linspace(0, 1, 9).expand(2, 1, 1, 9).requires_grad_()
        values = curve(levels, knots)
        torch.testing.assert_close(values.flatten(1), knots)
        values.sum().backward()
        self.assertTrue((levels.grad >= 0).all())
        model = ReprojectionCIDNet().eval()
        with torch.no_grad():
            model.feedback[-1].weight.normal_(std=0.02)
            low = torch.rand(2, 3, 24, 32)
            plain = model(low)
            model.trans.gated2, model.trans.alpha = True, 0.8
            torch.testing.assert_close(model(low), 0.8 * plain)
        self.assertFalse(any(p.requires_grad for p in model.curve.parameters()))

    def test_no_donor_fallback_and_valid_within_bin_shuffle(self):
        model = ReferenceColorCIDNet()
        with torch.no_grad():
            model.fuse[-1].weight.fill_(0.01)
        features = torch.ones(1, 72, 4, 4)
        hvi = torch.zeros(1, 3, 16, 16)
        torch.testing.assert_close(model.retrieve(features, features, hvi), features, rtol=0, atol=0)
        # Identical descriptors on either side of an illumination boundary match.
        hvi[:, 2, :, 8:] = 0.3
        hvi[:, 2, :, -4:] = 0.5
        out = model.retrieve(features, features, hvi)
        self.assertGreater((out[..., :2] - features[..., :2]).abs().sum().item(), 0.)
        torch.testing.assert_close(out[..., 2:], features[..., 2:], rtol=0, atol=0)
        values = torch.arange(5.).view(1, 5, 1)
        light = torch.tensor([[0.1, 0.12, 0.31, 0.32, 0.13]])
        valid = torch.tensor([[True, True, True, True, False]])
        self.assertEqual(shuffled_donors(values, light, valid).flatten().tolist(), [1, 0, 3, 2, 4])

    def test_parameter_budget_and_batched_backward(self):
        for cls, count in [(AdaptiveCoordinateCIDNet, 2275832), (StepCIDNet, 2285911),
                           (ReprojectionCIDNet, 2323127), (ReferenceColorCIDNet, 2344618),
                           (OrderedCoordinateCIDNet, 2323388)]:
            with self.subTest(cls=cls.__name__):
                model = cls()
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                batch = torch.rand(2, 3, 24, 32)
                pred = model(batch)
                self.assertEqual(pred.shape, batch.shape)
                F.mse_loss(pred, batch).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))


if __name__ == '__main__':
    unittest.main()
