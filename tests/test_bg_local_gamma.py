import argparse
import unittest

import torch
from torch.nn import functional as F

from experiments import ay, bg_local
from experiments.bg_local_gamma import GammaLocalCIDNet
from experiments.runner import Objective


class GammaLocalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.rgb = torch.rand(2, 3, 24, 32) * .8 + .1
        self.model = GammaLocalCIDNet()
        self.beta = torch.tensor([.25, .8]).view(2, 1, 1, 1)
        self.gamma = torch.tensor([.65, 1.6]).view(2, 1, 1, 1)

    @torch.inference_mode()
    def test_initialization_matches_bg_local_with_shared_weights(self):
        old = bg_local.LocalCIDNet().eval()
        model = self.model.eval()
        model.load_state_dict(old.state_dict(), strict=False)
        hvi, stem, beta, rgb, gamma = model.input_features(self.rgb)
        torch.testing.assert_close(gamma, torch.ones_like(self.gamma))
        torch.testing.assert_close((hvi, stem, beta, rgb), old.input_features(self.rgb))
        torch.testing.assert_close(model(self.rgb), old(self.rgb))

    @torch.inference_mode()
    def test_per_image_gamma_preserves_hue_and_changes_radius_only(self):
        rgb = self.rgb[:1].expand_as(self.rgb)
        beta = self.beta[:1].expand_as(self.beta)
        old = bg_local.LocalCIDNet().encode_color(rgb, beta)
        state = self.model.encode_color(rgb, beta, self.gamma)
        hv, light = state.split((2, 1), 1)
        torch.testing.assert_close(light, old[:, 2:])
        torch.testing.assert_close(F.normalize(hv, dim=1), F.normalize(old[:, :2], dim=1))
        ratio = rgb.amin(1, keepdim=True) / rgb.amax(1, keepdim=True)
        radius = self.model.radius(light) * (1 - ratio.pow(self.gamma))
        torch.testing.assert_close(hv.norm(dim=1, keepdim=True), radius)
        self.assertFalse(torch.allclose(hv[0], hv[1]))

    @torch.inference_mode()
    def test_mixed_beta_gamma_round_trip(self):
        state = self.model.encode_color(self.rgb, self.beta, self.gamma)
        rgb = self.model.decode_color(state, self.beta, self.gamma)
        torch.testing.assert_close(rgb, self.rgb, atol=3e-6, rtol=3e-6)

    @torch.inference_mode()
    def test_saturation_gate_applies_after_inverse_mapping(self):
        self.model.trans.gated = True
        self.model.trans.alpha_s = 1.3
        light = torch.full_like(self.gamma, .5)
        red = self.model.radius(light) * (1 - .6 ** self.gamma)
        state = torch.cat((red, torch.zeros_like(red), light), 1)
        out = self.model.decode_color(state, torch.zeros_like(light), self.gamma)
        # S = .4, gated S = .52. With beta=0 the peak stays at .5.
        expected = torch.tensor([.5, .24, .24]).view(1, 3, 1, 1)
        torch.testing.assert_close(out, expected.expand_as(out))

    def test_black_gray_and_saturated_pixels_have_finite_gradients(self):
        pixels = torch.tensor([[0., 0., 0.], [.4, .4, .4], [1., 0., 0.],
                               [0., 1., 0.], [0., 0., 1.], [1., 1., 0.]])
        rgb = pixels.T[None, :, None, :].repeat(2, 1, 1, 1).requires_grad_()
        beta, gamma = self.beta.requires_grad_(), self.gamma.requires_grad_()
        state = self.model.encode_color(rgb, beta, gamma)
        out = self.model.decode_color(state, beta, gamma)
        torch.testing.assert_close(state[:, :2, :, :2], torch.zeros_like(state[:, :2, :, :2]))
        torch.testing.assert_close(out, rgb, atol=2e-6, rtol=0.)
        grads = torch.autograd.grad(out.sum() + state.sum(), (rgb, beta, gamma, state))
        for grad in grads:
            self.assertTrue(grad.isfinite().all())

    @torch.inference_mode()
    def test_beta_override_keeps_predicted_gamma(self):
        model = self.model.eval()
        model.gamma_out.weight.normal_()
        _, _, _, rgb, gamma = model.input_features(self.rgb)
        self.assertFalse(torch.allclose(gamma[0], gamma[1]))
        hvi = model.encode_color(rgb, self.beta, gamma)
        stem = model.encode_intensity_input(rgb, hvi[:, 2:])
        state = model.estimate(hvi, stem, self.beta, rgb).state
        expected = model.decode_color(state, self.beta, gamma)
        torch.testing.assert_close(model.forward_with_beta(rgb, self.beta), expected)

    def test_training_updates_gamma_from_neutral_initialization(self):
        parser = argparse.ArgumentParser()
        bg_local.local_options(parser)
        args = parser.parse_args([])
        bg_local.configure(self.model, vars(args))
        objective = Objective(0., ssim_weight=0., edge_weight=0.)
        self.rgb[:, :, :4, :4] = 0.
        loss = bg_local.backward(self.model, self.rgb, ay.thumbnail(self.rgb),
                                 torch.rand_like(self.rgb), objective, args)
        self.assertTrue(torch.isfinite(loss))
        for head in (self.model.gamma_out, self.model.beta_out):
            grad = head.weight.grad
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.abs().max().item(), 0.)


if __name__ == '__main__':
    unittest.main()
