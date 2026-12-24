import argparse
import unittest
from unittest.mock import patch

import torch

from experiments import bg_local, bg_local_analysis, bg_local_direction as direction
from experiments.exposure_axis import axis_weights, coordinate_response
from experiments.runner import Objective


def setup(scheme, *flags):
    parser = argparse.ArgumentParser()
    direction.options(parser)
    args = parser.parse_args(['--scheme', scheme, *flags])
    net = direction.DirectionLocalCIDNet()
    direction.configure(net, vars(args))
    return net, args


class DirectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.low = .05 + .4 * torch.rand(2, 3, 24, 32)
        self.target = .05 + .8 * torch.rand_like(self.low)

    @torch.no_grad()
    def test_p_and_anchor_matched_inputs_different_output_and_supervision(self):
        p, _ = setup('e2')
        a, _ = setup('e3')
        a.load_state_dict(p.state_dict())
        first = p.input_features(self.low)
        second = a.input_features(self.low)
        for x, y in zip(first, second):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        torch.testing.assert_close(p.estimate(*first), a.estimate(*second))
        _, _, beta, x, weights = first
        target = a.target_intensity(self.target, beta, weights)
        torch.testing.assert_close(target, (self.target * axis_weights(x)).sum(1, True))
        self.assertFalse(torch.allclose(p.target_intensity(self.target, beta, weights), target))
        self.assertFalse(torch.allclose(p(x), a(x)))
        # No cached weight map from another prediction may affect the inverse.
        a(self.target[:1])
        torch.testing.assert_close(a.decode_color(first[0], beta, weights), x)

    @torch.no_grad()
    def test_roundtrip_and_reference_projection(self):
        x = self.low.clone()
        x[:, :, :3, 0] = torch.eye(3)
        x[..., 1] = 0.
        x[..., 2] = .1
        for scheme in direction.SCHEMES:
            with self.subTest(scheme=scheme):
                m, _ = setup(scheme)
                hvi, _, beta, _, w = m.input_features(x)
                torch.testing.assert_close(m.decode_color(hvi, beta, w), x, atol=2.e-6, rtol=1.e-5)
                # Synthetic output with changed hue but in-gamut target intensity.
                state = m.encode_color(self.target, beta, w)
                recovered = m.decode_color(state, beta, w)
                torch.testing.assert_close(recovered, self.target, atol=3.e-6, rtol=1.e-5)
                if scheme == 'e3':
                    torch.testing.assert_close((w * recovered).sum(1, True), state[:, 2:])
                m.trans.gated2 = True
                m.trans.alpha = .8
                torch.testing.assert_close(m.decode_color(hvi, beta, w), x * .8, atol=2.e-6, rtol=1.e-5)

    @torch.no_grad()
    def test_combining_attention_with_same_blended_coordinate(self):
        blend, _ = setup('e4', '--fixed-beta', '.6')
        ref = blend.input_features(self.low)
        for scheme in ('e5', 'e6'):
            guided, _ = setup(scheme, '--fixed-beta', '.6')
            guided.load_state_dict(blend.state_dict())
            torch.testing.assert_close(guided.input_features(self.low), ref)
            torch.testing.assert_close(guided.forward_with_beta(self.low, .6), guided(self.low))

    @torch.no_grad()
    def test_local_basis_matches_blended_coordinate_and_smoothing(self):
        m, _ = setup('e4', '--fixed-beta', '.7', '--anchor-window', '5', '--no-orthogonalization')
        hvi, _, beta, x, w = m.input_features(self.low)
        torch.testing.assert_close(w, axis_weights(x, 5))
        diff = coordinate_response(x, w, 'blend')
        torch.testing.assert_close(hvi[:, 2:].log(), x.amax(1, True).log() + beta * diff)
        _, color = m.local_basis(x, hvi[:, 2:])
        torch.testing.assert_close(color, bg_local.remove_block_mean(diff))

    @torch.no_grad()
    def test_uniform_weight_matches_unmodified_path_including_lca6_message(self):
        m, _ = setup('e6')
        torch.nn.init.normal_(m.color_head[-1].weight, std=.1)
        args = m.input_features(self.low)
        off, _ = m.estimate_with_stages(*args, drift_mode='off')
        constant, uniform = m.estimate_with_stages(*args, drift_mode='constant')
        for s in uniform:
            self.assertTrue((s.gate == s.gate[:, :, :1, :1]).all())
        for a, b in zip(off, constant):
            torch.testing.assert_close(a, b, atol=3.e-6, rtol=2.e-5)
        e3, _ = setup('e3')
        e3.load_state_dict(m.state_dict())
        torch.testing.assert_close(e3.estimate(*args), off)

    def test_interactions_and_active_readouts_receive_reconstruction_gradients(self):
        for scheme in ('e5', 'e6'):
            m, _ = setup(scheme)
            with patch.object(m.I_LCA5, 'forward', side_effect=AssertionError), \
                    patch.object(direction, 'weighted_lca', wraps=direction.weighted_lca) as calls:
                out = m(self.low)
                (out - self.target).abs().mean().backward()
            blocks = {call.args[0] for call in calls.call_args_list}
            levels = (2,) if scheme == 'e5' else range(1, 7)
            expected = {getattr(m, f'{branch}_LCA{level}') for branch in ('HV', 'I') for level in levels
                        if not (branch == 'I' and level == 5)}
            self.assertEqual(blocks, expected)
            self.assertEqual(len(calls.call_args_list), len(expected))
            self.assertIsNone(m.I_LCA5.ffn.q.weight.grad)
            for block in expected:
                self.assertGreater(block.ffn.kv.weight.grad.abs().sum().item(), 0.)
            for head in m.readouts.values():
                if scheme == 'e6':
                    self.assertGreater(head.weight.grad.abs().sum().item(), 0.)
                else:
                    self.assertIsNone(head.weight.grad)

    def test_training_and_black_inputs_are_finite(self):
        low = self.low.clone()
        low[0] = 0
        low[1, :2, :, ::2] = 0
        target = self.target.clone()
        target[0] = 0
        objective = Objective(0, edge_weight=0, ssim_weight=0)
        for scheme in direction.SCHEMES:
            m, args = setup(scheme)
            trainer = direction.DirectionTraining()
            trainer.before_epoch(m, args, 1)
            loss = trainer.backward(m, low, None, target, objective, args)
            self.assertTrue(torch.isfinite(loss))
            for name, param in m.named_parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), (scheme, name))
            stats = trainer.after_epoch(m, args, 1)
            self.assertEqual(set(stats), set(direction.METRICS))
            if scheme == 'e6':
                self.assertGreater(stats['gate_std'], 0.)
                self.assertGreater(stats['readout_loss'], 0.)

    @torch.no_grad()
    def test_gate_controls_and_odd_image_diagnostics(self):
        m, _ = setup('e6')
        features = m.input_features(self.low)
        _, stages = m.estimate_with_stages(*features)
        self.assertEqual([stage.ray.shape[2:] for stage in stages],
                         [(12, 16), (6, 8), (3, 4), (3, 4), (6, 8), (12, 16)])
        for s in stages:
            self.assertTrue((s.ray.amax(1) == 1).all())
            self.assertTrue(((s.gate >= 0.) & (s.gate <= 1.)).all())
        _, shuffled = m.estimate_with_stages(*features, drift_mode='shuffle')
        torch.testing.assert_close(shuffled[0].gate, torch.roll(stages[0].gate, (6, 8), (-2, -1)))
        row = bg_local_analysis.analyze_image(m, self.low[:1, :, :-1, :-1],
                                              self.target[:1, :, :-1, :-1], check_gate=True)
        self.assertLess(row['max_mean_drift'], 1.e-5)
        self.assertGreater(row['lca6_gate_std'], 0.)
        self.assertGreater(row['gate_off_output_change'], 0.)
        self.assertNotIn('gamma', row)

    def test_configuration_and_ablation_guards(self):
        for opts in [('e3', '--fixed-beta', '.7'), ('e4', '--fixed-beta', 'nan'),
                     ('e2', '--anchor-window', '5'), ('e5', '--readout-weight', '1'),
                     ('e3', '--drift-mode', 'constant'), ('e6', '--readout-weight', '-1'),
                     ('e6', '--drift-mode', 'off', '--readout-weight', '.1')]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                setup(*opts)


if __name__ == '__main__':
    unittest.main()
