import argparse
import unittest
from unittest.mock import patch

import torch

from experiments import ay, bg_local, bg_local_analysis, bg_local_dynamic, bg_local_rms
from experiments.runner import Objective


class RMSCoordinateTest(unittest.TestCase):
    def test_coordinate_endpoints_inverse_and_black_pixels(self):
        model = bg_local_rms.RMSLocalCIDNet()
        rgb = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.],
                            [.3, .3, .3], [.2, .9, .4], [.6, .4, .1]])
        rgb = rgb.T.reshape(1, 3, 2, 3).requires_grad_()
        peak = rgb.amax(1, keepdim=True)
        rms = rgb.square().mean(1, keepdim=True).sqrt()
        torch.testing.assert_close(model.target_intensity(rgb, 0.), peak)
        torch.testing.assert_close(model.target_intensity(rgb, 1.), rms)
        beta = torch.tensor(.37, requires_grad=True)
        state = model.encode_color(rgb, beta)
        torch.testing.assert_close(state[:, 2:], peak.pow(1 - beta) * rms.pow(beta))
        torch.testing.assert_close(model.decode_color(state, beta), rgb, atol=2.e-6, rtol=2.e-6)
        model.target_intensity(rgb, beta).sum().backward()
        self.assertTrue(rgb.grad.isfinite().all())
        self.assertTrue(beta.grad.isfinite())

    def test_local_colour_direction_tracks_the_same_rms_coordinate(self):
        model = bg_local_rms.RMSLocalCIDNet()
        model.orthogonal = False
        rgb = .05 + .9 * torch.rand(2, 3, 8, 12, dtype=torch.float64)
        low = model.target_intensity(rgb, .25)
        high = model.target_intensity(rgb, .75)
        _, direction = model.local_basis(rgb, low)
        expected = bg_local.remove_block_mean(2 * (high.log() - low.log()))
        torch.testing.assert_close(direction, expected)


class DynamicLocalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.rgb = .05 + .8 * torch.rand(2, 3, 24, 32)
        self.model = bg_local_dynamic.DynamicLocalCIDNet()

    @torch.no_grad()
    def test_zero_gates_reproduce_both_baselines_and_one_context_per_forward(self):
        m = self.model.eval()
        self.assertEqual(sum(p.numel() for p in m.modulators.parameters()), 49 * (36 + 72 + 144))
        with patch.object(m.beta_features, 'forward', wraps=m.beta_features.forward) as extract:
            m(self.rgb)
            self.assertEqual(extract.call_count, 1)
        for equal, base_cls in [(False, bg_local.LocalCIDNet), (True, bg_local_rms.RMSLocalCIDNet)]:
            with self.subTest(equal=equal):
                base = base_cls().eval()
                torch.nn.init.normal_(base.beta_out.weight, std=.15)
                torch.nn.init.normal_(base.color_head[-1].weight, std=.15)
                m.load_state_dict(base.state_dict(), strict=False)
                m.equal_weights = equal
                torch.testing.assert_close(m(self.rgb), base(self.rgb))
                beta = torch.tensor([.15, .85]).view(-1, 1, 1, 1)
                torch.testing.assert_close(m.forward_with_beta(self.rgb, beta),
                                           base.forward_with_beta(self.rgb, beta))

    @torch.no_grad()
    def test_only_the_five_active_updates_are_modulated(self):
        # Build a reference using the original network's forwards. Keep the
        # raw CAB message for the local colour head while scaling the update.
        base = bg_local.LocalCIDNet().eval()
        torch.nn.init.normal_(base.beta_out.weight, std=.2)
        torch.nn.init.normal_(base.color_head[-1].weight, std=.15)
        m = self.model.eval()
        m.load_state_dict(base.state_dict(), strict=False)
        slopes = {proj.out_channels: torch.linspace(-.8, .8, proj.out_channels).view(1, -1, 1, 1)
                  for proj in m.modulators.values()}
        for proj in m.modulators.values():
            proj.weight.copy_(slopes[proj.out_channels].transpose(0, 1))
        small = torch.rand(2, 3, 64, 64)
        features = base.input_features(self.rgb, small)
        z = base.beta_features(small)
        beta = features[2]

        def modulate(_, args, result):
            full = result[0] if isinstance(result, tuple) else result
            gain = m.modulation_strength * (slopes[full.shape[1]] * value).tanh()
            changed = full + gain * (full - args[0])
            return (changed, result[1]) if isinstance(result, tuple) else changed

        for level in (1, 2, 3, 4, 6):
            handle = getattr(base, f'I_LCA{level}').register_forward_hook(modulate)
            self.addCleanup(handle.remove)
        z_sum = z.sum(1, keepdim=True)
        for mode, value in [('joint', z_sum + beta), ('features', z_sum), ('beta', beta)]:
            with self.subTest(mode=mode), patch.object(m.I_LCA5, 'forward', side_effect=AssertionError):
                m.condition_mode = mode
                reference = base.estimate(*features)
                actual = m.estimate(*m.input_features(self.rgb, small))
                torch.testing.assert_close(actual.b, reference.b)
                torch.testing.assert_close(actual.state, reference.state)
        # Evaluation can substitute beta; keep the input image's own context.
        m.condition_mode = 'joint'
        override = torch.tensor([.1, .9]).view(2, 1, 1, 1)
        value = base.beta_features(ay.thumbnail(self.rgb)).sum(1, keepdim=True) + override
        torch.testing.assert_close(m.forward_with_beta(self.rgb, override),
                                   base.forward_with_beta(self.rgb, override))

    def test_training_reaches_modulators_and_preserves_the_bypass(self):
        m = self.model
        parser = argparse.ArgumentParser()
        bg_local_dynamic.options(parser)
        args = parser.parse_args([])
        bg_local_dynamic.configure(m, vars(args))
        objective = Objective(0., ssim_weight=0., edge_weight=0.)
        loss = bg_local_dynamic.backward(m, self.rgb, ay.thumbnail(self.rgb), torch.rand_like(self.rgb),
                                         objective, args)
        self.assertTrue(loss.isfinite())
        params = [proj.weight for proj in m.modulators.values()]
        params += [getattr(m, f'I_LCA{i}').ffn.kv.weight for i in (1, 2, 3, 4, 6)]
        for p in params + [m.beta_out.weight, m.color_head[-1].weight, m.contrast_head[-1].weight]:
            self.assertIsNotNone(p.grad)
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.abs().max().item(), 0.)
        self.assertTrue(all(p.grad is None for p in m.I_LCA5.parameters()))

    @torch.no_grad()
    def test_fixed_shared_and_overridden_beta(self):
        m = self.model.eval()
        for proj in m.modulators.values():
            proj.weight.fill_(.25)
        for mode in ('fixed', 'shared'):
            m.beta_mode = mode
            inputs = m.input_features(self.rgb)
            pred = m.decode_color(m.predict_state(*inputs), inputs[2])
            torch.testing.assert_close(pred, m.forward_with_beta(self.rgb, inputs[2].flatten()[0].item()))

    @torch.no_grad()
    def test_dynamic_analysis_keeps_context_out_of_the_color_decoder(self):
        m = self.model.eval()
        m.equal_weights = True
        m.condition_mode = 'beta'
        m.modulators['36'].weight.fill_(1.)
        row = bg_local_analysis.analyze_image(m, self.rgb[:1], self.rgb[1:])
        self.assertGreater(row['gain_36_abs'], 0.)
        self.assertEqual(row['gain_144_abs'], 0.)
        self.assertNotIn('gamma', row)


if __name__ == '__main__':
    unittest.main()
