"""Check bilateral interpolation, channel order, identity init and gradient flow."""
import unittest

import torch

from experiments.hue_bilateral import BilateralMapping, affine_delta, slice_grid


class BilateralMappingTest(unittest.TestCase):
    def test_trilinear_slice_uses_image_position_and_intensity_knots(self):
        grid = torch.arange(8.).view(1, 1, 2, 2, 2)
        guide = torch.tensor([[[[0., .25, .5], [.5, .75, 1.], [1., .5, 0.]]]])
        expected = torch.tensor([[[[0., 1.5, 3.], [3., 4.5, 6.], [6., 4.5, 3.]]]])
        torch.testing.assert_close(slice_grid(grid, guide), expected)

    def test_per_pixel_rgb_channel_mixing_and_bias(self):
        x = torch.rand(2, 3, 5, 7)
        coeff = torch.zeros(2, 12, 5, 7)
        coeff[:, 2] = .5
        coeff[:, 4] = -1.
        coeff[:, 11] = .25
        expected = torch.stack((x[:, 2] * .5, -x[:, 0], torch.full_like(x[:, 0], .25)), 1)
        torch.testing.assert_close(affine_delta(coeff, x), expected)

    def test_identity_and_gradient_paths_on_odd_sized_eighth_features(self):
        torch.manual_seed(81)
        model = BilateralMapping()
        low = torch.rand(2, 3, 24, 40)
        low[0].zero_()
        intensity = low[:, :1].clone().requires_grad_()
        draft = torch.rand_like(low)
        hv = torch.randn(2, 72, 6, 10, requires_grad=True)
        light = torch.randn_like(hv, requires_grad=True)
        inputs = low, intensity, draft, hv, light
        out = model(*inputs)
        self.assertTrue(torch.equal(out, torch.zeros_like(draft)))
        target = torch.randn_like(out)
        (out * target).sum().backward()
        for head in (model.coefficients, model.local[-1]):
            self.assertGreater(head.weight.grad.abs().sum().item(), 0.)
        torch.optim.SGD(model.parameters(), lr=.01).step()
        model.zero_grad(set_to_none=True)
        delta = model(*inputs)
        self.assertLessEqual(delta.abs().max().item(), .200001)
        (delta * target).sum().backward()
        for tensor in [hv, light, intensity, *model.parameters()]:
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0.)


if __name__ == '__main__':
    unittest.main()
