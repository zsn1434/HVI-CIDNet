import unittest
from types import SimpleNamespace

import torch

from experiments import ay, bf, bg
from experiments.aa import thumbnail
from experiments.runner import Objective


class CoordinateVariantsTest(unittest.TestCase):
    def test_original_bg_correction_heads_can_be_ablated_independently(self):
        model = bg.AgreementCIDNet()
        with torch.no_grad():
            model.coarse[-1].bias.fill_(0.15)
            model.fine[-1].weight.normal_(std=0.02)
        hvi = torch.rand(2, 3, 16, 24)
        proposal = torch.rand_like(hvi) * 0.15
        with torch.no_grad():
            after_coarse = model.coarse_residual(hvi, proposal)
            for coarse in (False, True):
                for fine in (False, True):
                    with self.subTest(coarse=coarse, fine=fine):
                        model.coarse_enabled = coarse
                        model.fine_enabled = fine
                        expected = after_coarse if coarse else proposal
                        if fine:
                            expected = expected + model.fine(torch.cat((hvi, expected), 1))
                        torch.testing.assert_close(model.refine_residual(hvi, proposal), expected, rtol=0, atol=0)

    def test_near_gray_bg_decode_has_finite_gradients(self):
        model = bg.AgreementCIDNet()
        color = torch.tensor([[[[0., 1e-23, -1e-23, -1e-8, 0.2]],
                               [[0., -2e-23, 1e-23, -1e-8, -0.1]]]])
        state = torch.cat((color, torch.full_like(color[:, :1], 0.0023)), dim=1).requires_grad_()
        beta = state.new_full((1, 1, 1, 1), 0.12)
        prediction = model.decode_color(state, beta)
        torch.testing.assert_close(prediction[..., :3], torch.full_like(prediction[..., :3], 0.0023))
        (prediction - 0.2).abs().mean().backward()
        self.assertTrue(torch.isfinite(state.grad).all())
        self.assertGreater(state.grad[:, :2, :, -1].abs().sum().item(), 0.)

    def test_preclamp_light_loss_drives_black_bg_output_up(self):
        torch.manual_seed(42)
        model = bg.AgreementCIDNet()
        with torch.no_grad():
            model.fine[-1].bias[2] = -0.2
        low = torch.rand(2, 3, 24, 32) * 0.012
        target = 0.18 + 12 * low
        small = thumbnail(low)
        objective = Objective(perceptual_weight=0, l1_weight=1, ssim_weight=0, edge_weight=0, hvi_weight=1)
        self.assertEqual(model(low).count_nonzero().item(), 0)
        bg.backward(model, low, small, target, objective, SimpleNamespace(preclamp_i_weight=None))
        self.assertEqual(model.fine[-1].bias.grad[2].item(), 0.)
        model.zero_grad(set_to_none=True)
        bg.backward(model, low, small, target, objective, SimpleNamespace(preclamp_i_weight=1.))
        self.assertLess(model.fine[-1].bias.grad[2].item(), 0.)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_reflection_preserves_detail_and_transports_frames(self):
        torch.manual_seed(10)
        center = torch.rand(2, 3, 4, 5)
        beta = torch.tensor([0.2, 0.8]).view(2, 1, 1, 1)
        src = bf.reflector(center, beta)
        dst = bf.reflector(1 - center, beta)
        rgb_detail = torch.randn(2, 3, 4, 4, 5)
        rgb_detail = rgb_detail - rgb_detail.mean(2, keepdim=True)
        old = bf.reflect(rgb_detail, src)
        new = bf.reflect(bf.reflect(old, src), dst)
        torch.testing.assert_close(bf.reflect(new, dst), rgb_detail, rtol=1e-5, atol=3e-6)
        torch.testing.assert_close(new.square().sum(1), old.square().sum(1))
        torch.testing.assert_close(new.mean(2), torch.zeros_like(center), atol=3e-7, rtol=0)
        normal = torch.nn.functional.normalize(torch.lerp((center / 0.04).softmax(1),
                                               center.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), beta), dim=1)
        torch.testing.assert_close(-old[:, 0], (rgb_detail * normal.unsqueeze(2)).sum(1))

    def test_neighbor_agreement_and_conservative_propagation(self):
        x = torch.rand(1, 3, 8, 10)
        a, b = bg.complementary_views(x, 0.3)
        af, bf_view = bg.complementary_views(x.flip(-1), 0.3)
        torch.testing.assert_close(af.flip(-1), b)
        torch.testing.assert_close(bf_view.flip(-1), a)
        scale = torch.ones(1, 3, 1, 1)
        weights = bg.conductance(a, b, scale)
        for value, swapped in zip(weights, bg.conductance(b, a, scale)):
            torch.testing.assert_close(value, swapped)
            self.assertTrue(((0 <= value) & (value <= 1)).all())
        smooth = bg.diffuse(x[..., ::2, ::2], weights)
        torch.testing.assert_close(smooth.sum((-1, -2)), x[..., ::2, ::2].sum((-1, -2)))
        step = torch.zeros(1, 3, 4, 4)
        step[..., 2:] = 1
        self.assertTrue((bg.conductance(step, step, scale)[0][..., 1] < 0.1).all())
        self.assertTrue((bg.conductance(step, -step, scale)[0] == 1).all())

    def test_controls_and_full_backprop(self):
        torch.manual_seed(34)
        rgb = torch.rand(2, 3, 32, 40)
        baseline = ay.AdaptiveCoordinateCIDNet()
        for cls in (bf.FrameSkipCIDNet, bg.AgreementCIDNet):
            model = cls()
            self.assertLess(sum(p.numel() for p in model.parameters()), 2_617_563)
            model.load_state_dict(baseline.state_dict(), strict=False)
            for enc, dec in ((False, False), (True, False), (False, True), (True, True)):
                model.encoder_enabled, model.decoder_enabled = enc, dec
                out = model(rgb)
                self.assertTrue(out.isfinite().all())
                if not enc and not dec:
                    torch.testing.assert_close(out, baseline(rgb), rtol=0, atol=0)
            out.mean().backward()
            modules = ((model.down_color[-1], model.preview, model.lift_color) if cls is bf.FrameSkipCIDNet
                       else (model.propagated, model.prior[0], model.skip_weight[-1]))
            for layer in (*modules, model.beta_out):
                grad = layer.weight.grad
                self.assertTrue(grad.isfinite().all())
                self.assertGreater(grad.abs().sum().item(), 0.)
            if cls is bf.FrameSkipCIDNet:
                model.move_frame, model.frame_mode = False, 'fixed'
            else:
                model.uniform_edges, model.blind_skip = True, True
            for mode in ('shared', 'max', 'luma'):
                model.beta_mode = mode
                self.assertTrue(model(rgb).isfinite().all())
