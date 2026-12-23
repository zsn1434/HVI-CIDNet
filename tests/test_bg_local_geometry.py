import argparse
import math
import unittest

import torch
from torch.nn import functional as F

from experiments import (
    ay,
    bg_local,
    bg_local_analysis,
    bg_local_geometry,
    bg_local_response,
)
from experiments.response_attention import response_cab
from experiments.runner import Objective
from net.LCA import CAB


def setup(scheme, *extra):
    parser = argparse.ArgumentParser()
    bg_local_geometry.options(parser)
    args = parser.parse_args(['--scheme', scheme, *extra])
    model = bg_local_geometry.GeometryLocalCIDNet()
    bg_local_geometry.configure(model, vars(args))
    return model, args


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(314)
        self.rgb = .03 + .7 * torch.rand(2, 3, 24, 32)

    def test_distinct_inputs_match_two_weighted_attentions(self):
        cab = CAB(8, 2, bias=False).double()
        x, y, x2, y2 = torch.randn(4, 2, 8, 4, 5, dtype=torch.float64)
        w = torch.rand_like(x[:, :1])

        def attention(q_input, kv_input, mask):
            q = cab.q_dwconv(cab.q(q_input))
            k, v = cab.kv_dwconv(cab.kv(kv_input)).chunk(2, dim=1)
            q, k = (F.normalize((t * mask.sqrt()).reshape(2, 2, 4, 20), dim=-1) for t in (q, k))
            a = ((q @ k.transpose(-1, -2)) * cab.temperature).softmax(-1)
            return (a @ v.reshape(2, 2, 4, 20)).reshape_as(q_input)

        expected = cab.project_out((1 - w) * attention(x, y, 1 - w) + w * attention(x2, y2, w))
        out = response_cab(cab, x, y, w, responsive_x=x2, responsive_y=y2)
        torch.testing.assert_close(out, expected)

    @torch.no_grad()
    def test_e3_starts_as_response_and_e4_e5_as_local(self):
        base = bg_local.LocalCIDNet().eval()
        response = bg_local_response.ResponseLocalCIDNet().eval()
        response.load_state_dict(base.state_dict())
        for scheme in ('e3', 'e4', 'e5'):
            model, _ = setup(scheme)
            model.load_state_dict(base.state_dict(), strict=False)
            expected = response(self.rgb) if scheme == 'e3' else base(self.rgb)
            torch.testing.assert_close(model.eval()(self.rgb), expected, atol=2.e-5, rtol=1.e-5)

    @torch.no_grad()
    def test_e3_zero_gate_matches_structure_and_e5_routes_each_chroma_part(self):
        model, _ = setup('e3')
        model.query_shift.weight.normal_()
        model.kv_shift.weight.normal_()
        hvi, _, beta, rgb = model.input_features(self.rgb)
        guide, w = model.guidance(rgb, hvi, beta, with_gate=True)
        hv, light = torch.randn(2, 2, 72, 6, 8)
        zero = torch.zeros_like(w)
        actual = model.exchange_geometry(hv, light, hvi, guide=guide, gate=zero)
        torch.testing.assert_close(actual, model.exchange_structure(hv, light, hvi, guide=guide))
        model.scheme = 'e5'
        zeros = torch.zeros_like(guide.residual)
        for p, cut in [(0., guide._replace(residual=zeros)), (1., guide._replace(parallel=zeros))]:
            gate = torch.full_like(w, p)
            actual = model.exchange_geometry(hv, light, hvi, guide=guide, gate=gate)
            expected = model.exchange_structure(hv, light, hvi, guide=cut)
            torch.testing.assert_close(actual, expected)
            self.assertIs(actual[0], hv)
            self.assertIs(actual[1], light)

    @torch.no_grad()
    def test_fixed_beta_keeps_local_selector_and_same_weights_give_same_network(self):
        learned, _ = setup('e5')
        learned.beta_out.bias.zero_()
        learned.axis.score[-1].bias[0] = 2.
        fixed, args = setup('e6')
        fixed.load_state_dict(learned.state_dict())
        self.assertEqual((args.beta_mode, args.fixed_beta), ('fixed', .5))
        hvi, _, beta, rgb = fixed.input_features(self.rgb)
        guide, gate = fixed.guidance(rgb, hvi, beta, with_gate=True)
        self.assertEqual(beta.unique().tolist(), [.5])
        self.assertGreater((guide.beta - .5).abs().max().item(), .001)
        self.assertGreater(gate.max().item(), 0.)
        torch.testing.assert_close(fixed(self.rgb), learned(self.rgb))
        fixed.beta_out.bias.fill_(12.)
        torch.testing.assert_close(fixed(self.rgb), learned(self.rgb))
        fixed.structure_axis = 'global'
        _, gate = fixed.guidance(rgb, hvi, beta, with_gate=True)
        self.assertEqual(gate.count_nonzero().item(), 0)

    def test_gradients_diagnostics_and_black_inputs(self):
        target = .1 + .75 * torch.rand_like(self.rgb)
        for scheme in bg_local_geometry.SCHEMES:
            with self.subTest(scheme=scheme):
                model, args = setup(scheme)
                with torch.no_grad():
                    # Exercise both parts after the selector leaves its zero initialization.
                    model.axis.score[-1].bias[0] = 1.3
                trainer = bg_local_geometry.GeometryTraining()
                trainer.before_epoch(model, args, 1)
                loss = trainer.backward(model, self.rgb, ay.thumbnail(self.rgb), target,
                                        Objective(0., ssim_weight=0., edge_weight=0.), args)
                self.assertTrue(loss.isfinite())
                row = trainer.after_epoch(model, args, 1)
                self.assertTrue(all(math.isfinite(v) for v in row.values()))
                self.assertGreater(row['gate_mean'], 0.)
                self.assertGreater(row['loss_structure'], 0.)
                self.assertEqual(row['valid_windows'], 1.)
                for field in ('floor_fraction', 'draft_out_fraction', 'active_fraction'):
                    self.assertTrue(0. <= row[field] <= 1.)
                self.assertEqual(model.beta_out.bias.grad is None, scheme == 'e6')
                self.assertEqual(model.query_shift.weight.grad is None, scheme == 'e4')
                for param in (model.I_LCA2.ffn.kv.weight, model.HV_LCA2.ffn.q.weight,
                              model.axis.score[-1].weight, model.contrast_head[-1].weight,
                              model.color_head[-1].weight):
                    self.assertTrue(param.grad.isfinite().all())
                    self.assertGreater(param.grad.abs().max().item(), 0.)
                if scheme != 'e4':
                    for adapter in (model.query_shift, model.kv_shift):
                        for grad in adapter.weight.grad.chunk(2, dim=1):
                            self.assertGreater(grad.abs().max().item(), 0.)
                model.zero_grad(set_to_none=True)
                dark = torch.zeros_like(self.rgb)
                output = model(dark)
                self.assertTrue(output.isfinite().all())
                output.mean().backward()
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(p.grad.isfinite().all(), name)

    def test_gate_diagnostic_on_odd_sized_image(self):
        model, _ = setup('e5')
        with torch.no_grad():
            model.axis.score[-1].bias[0] = 1.
            model.query_shift.weight.normal_()
            model.kv_shift.weight.normal_()
        rgb = self.rgb[:1, :, :21, :29]
        report = bg_local_analysis.analyze_image(model.eval(), rgb, rgb, check_gate=True)
        self.assertGreater(report['gate_zero_output_change'], 0.)
        self.assertGreater(report['gate_shift_output_change'], 0.)
        self.assertLess(report['max_mean_drift'], 1.e-5)

    def test_invalid_configs(self):
        with self.assertWarnsRegex(UserWarning, 'inactive'):
            setup('e4', '--structure-weight', '0')
        for scheme, extra in [('e4', ['--structure-weight', '-1']), ('e5', ['--fixed-beta', '.5']),
                              ('e6', ['--fixed-beta', '1.2']), ('e3', ['--beta-mode', 'shared'])]:
            with self.assertRaises(ValueError):
                setup(scheme, *extra)
