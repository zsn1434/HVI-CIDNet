"""Check gamut projection, frequency routing and the BC control paths."""
import unittest

import torch

from experiments.av import LiftingSkip
from experiments.ay import AdaptiveCoordinateCIDNet, luma
from experiments.bc import CoordinateDecoderCIDNet, GuidedCoordinateCIDNet, compose_rgb


class GuidedCoordinateTests(unittest.TestCase):
    def test_gamut_projection_preserves_target_coordinate_and_color_direction(self):
        ray = torch.tensor([1., 0.25, 0.1], dtype=torch.double).view(1, 3, 1, 1)
        ray = ray.expand(2, -1, -1, -1).clone().requires_grad_()
        light = torch.tensor([0.4, 0.9], dtype=torch.double).reshape(2, 1, 1, 1).requires_grad_()
        beta = torch.full_like(light, 0.8).requires_grad_()
        projected = compose_rgb(light, ray, beta, preserve_light=True)
        clipped = compose_rgb(light, ray, beta, preserve_light=False)
        level = (1 - beta) * projected.amax(1, keepdim=True) + beta * luma(projected)
        torch.testing.assert_close(level, light, atol=1e-12, rtol=0)
        torch.testing.assert_close(clipped[0], projected[0], atol=0, rtol=0)
        self.assertGreater((clipped[1] - projected[1]).abs().max().item(), 0.1)
        normalized = projected[1] / projected[1].max()
        original = ray[1]
        torch.testing.assert_close((1 - normalized[1]) / (1 - normalized[2]),
                                   (1 - original[1]) / (1 - original[2]))
        self.assertTrue((projected >= 0).all() and (projected <= 1).all())
        projected.square().mean().backward()
        for value in (ray, light, beta):
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_retention_changes_only_the_selected_detail_band(self):
        skip = LiftingSkip().double()
        skip.mode = 'fixed'
        feature = torch.randn(1, 36, 12, 16, dtype=torch.double)
        low, detail = skip.analyze(feature)
        deep = torch.zeros(1, 72, *low.shape[-2:], dtype=torch.double)
        retention = torch.ones_like(low[:, :3])
        torch.testing.assert_close(skip.reconstruct(deep, None, (low, detail), retention=retention),
                                   feature, atol=1e-12, rtol=0)
        retention[:, 1] = 0
        filtered = skip.reconstruct(deep, None, (low, detail), retention=retention)
        low_recovered, detail_recovered = skip.analyze(filtered)
        expected = detail.clone()
        expected[:, 36:72] = 0
        torch.testing.assert_close(low_recovered, low, atol=1e-12, rtol=0)
        torch.testing.assert_close(detail_recovered, expected, atol=1e-12, rtol=0)

    def test_decoder_control_matches_ay_and_joint_mode_backpropagates(self):
        image = torch.rand(2, 3, 24, 40)
        ay = AdaptiveCoordinateCIDNet()
        control = CoordinateDecoderCIDNet()
        control.load_state_dict(ay.state_dict(), strict=False)
        control.decoder_mode = 'hvi'
        with torch.no_grad():
            torch.testing.assert_close(control(image), ay(image), atol=0, rtol=0)

        model = GuidedCoordinateCIDNet()
        output = model(image)
        self.assertEqual(output.shape, image.shape)
        self.assertLess(sum(p.numel() for p in model.parameters()), 2617563)
        output.square().mean().backward()
        for layer in (model.band_gate[-1], model.beta_out, model.fine_chroma[-1]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        for module in (model, control):
            with torch.no_grad():
                plain = module(image)
                module.trans.alpha = 0.8
                module.trans.gated2 = True
                torch.testing.assert_close(module(image), 0.8 * plain, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
