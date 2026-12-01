import unittest

import torch

from experiments import ay, bf, bg


class CoordinateVariantsTest(unittest.TestCase):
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
