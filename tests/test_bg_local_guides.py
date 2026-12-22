import argparse
import unittest

import torch
from torch.nn import functional as F

from experiments import ay, bg_local, bg_local_analysis, bg_local_response, bg_local_structure
from experiments.runner import Objective
from experiments.structure_axis import (alignment_loss, dot, overlap_mean, select_beta, split_chroma,
                                        unit, windows)


def setup_model(module, cls, *options):
    parser = argparse.ArgumentParser()
    module.options(parser)
    args = parser.parse_args(options)
    net = cls()
    module.configure(net, vars(args))
    return net, args


STRUCTURE = (bg_local_structure, bg_local_structure.StructureLocalCIDNet)
RESPONSE = (bg_local_response, bg_local_response.ResponseLocalCIDNet)


class StructureTest(unittest.TestCase):
    def test_four_sites_overlap_and_split_in_space(self):
        x = torch.randn(2, 2, 4, 6, dtype=torch.float64)
        patches = F.unfold(x, 2).reshape(2, 2, 4, -1)
        torch.testing.assert_close(overlap_mean(patches, x.shape[-2:]), x)
        chroma = windows(x)
        axis = windows(torch.randn_like(x[:, :1]))
        aligned, remainder = split_chroma(chroma, axis)
        torch.testing.assert_close(aligned + remainder, chroma)
        torch.testing.assert_close(dot(axis, remainder), torch.zeros_like(dot(axis, remainder)))
        torch.testing.assert_close(split_chroma(chroma, -axis)[0], aligned)
        a, b = split_chroma(chroma, torch.zeros_like(axis))
        torch.testing.assert_close(a, torch.zeros_like(chroma))
        torch.testing.assert_close(b, chroma)

    def test_local_score_prefers_the_supported_axis_and_keeps_degenerate_prior(self):
        x = torch.tensor([1., -1., 1., -1.]).view(1, 1, 4, 1)
        y = torch.tensor([1., 1., -1., -1.]).view(1, 1, 4, 1)
        beta = torch.full((1, 1, 1, 1), .5)
        raw = torch.zeros(1, 3, 1, 1)
        score = lambda z: select_beta(x, z, beta, raw, .2).item()
        self.assertAlmostEqual(score(y), .5, places=5)
        raw[:, 0] = 2.
        self.assertLess(score(y), .5)
        self.assertAlmostEqual(score(2 * x), .5)
        self.assertAlmostEqual(score(x * 0.), .5)
        raw[:, 0], raw[:, 2] = 0., 2.
        self.assertGreater(score(y), .5)

    def test_equivalent_direction_and_radiometric_scaling(self):
        base = torch.tensor([[.2, .3], [.4, .5]]).reshape(1, 1, 2, 2)
        target = F.interpolate(base.repeat(1, 3, 1, 1), scale_factor=4)
        direction = windows(base.log()).requires_grad_()
        low = target * .2
        for kind in ('max', 'luma'):
            matched = alignment_loss(direction, low, target, kind)
            self.assertLess(abs(matched.item()), 1.e-5)
            torch.testing.assert_close(matched, alignment_loss(3. * direction, low, .75*target, kind))
            loss = alignment_loss(direction, low*0., target, kind)
            self.assertEqual(loss.item(), 0.)
            loss.backward()
            self.assertTrue(direction.grad.isfinite().all())

    def test_partial_and_fully_invalid_masks(self):
        low = torch.full((1, 3, 8, 12), .5)
        target = low.clone()
        target[:, :, :4] = .25
        low[:, :, 0, 0] = 0.
        direction = torch.tensor([[1., -1., 1., -1.]]).reshape(1, 1, 4, 1).repeat(1, 1, 1, 2)
        self.assertAlmostEqual(alignment_loss(direction, low, target, 'max').item(), 1.)
        low[..., -1] = 1.
        self.assertEqual(alignment_loss(direction, low, target, 'max').item(), 0.)


class GuidedModelsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.rgb = .05 + .7*torch.rand(2, 3, 24, 32)

    @torch.no_grad()
    def test_warm_start_and_baseline_paths(self):
        old = bg_local.LocalCIDNet()
        response, _ = setup_model(*RESPONSE, '--response-mode', 'off')
        structure, _ = setup_model(*STRUCTURE)
        response.load_state_dict(old.state_dict(), strict=True)
        structure.load_state_dict(old.state_dict(), strict=False)
        for model in [structure, response]:
            torch.testing.assert_close(old(self.rgb), model(self.rgb))
            torch.testing.assert_close(model.forward_with_beta(self.rgb, model.input_features(self.rgb)[2]),
                                       model(self.rgb))
        structure.projection_mode = 'off'
        torch.nn.init.normal_(structure.query_shift.weight)
        torch.testing.assert_close(old(self.rgb), structure(self.rgb))

    def test_training_reaches_selector_coordinate_both_messages_and_local_heads(self):
        target = .1 + .75 * torch.rand_like(self.rgb)
        for module, cls in [STRUCTURE, RESPONSE]:
            with self.subTest(name=module.VARIANT):
                model, opts = setup_model(module, cls)
                objective = Objective(0., ssim_weight=0., edge_weight=0.)
                loss = module.backward(model, self.rgb, ay.thumbnail(self.rgb), target, objective, opts)
                self.assertTrue(loss.isfinite())
                params = [model.beta_out.weight, model.I_LCA2.ffn.kv.weight, model.HV_LCA2.ffn.q.weight,
                          model.color_head[-1].weight, model.contrast_head[-1].weight]
                if module is bg_local_structure:
                    params += [model.axis.score[-1].weight, model.query_shift.weight, model.kv_shift.weight]
                for par in params:
                    self.assertTrue(par.grad.isfinite().all())
                    self.assertGreater(par.grad.abs().max().item(), 0.)

    @torch.no_grad()
    def test_local_selection_changes_only_projection_and_is_free_of_gt(self):
        model, _ = setup_model(*STRUCTURE)
        hvi, _, beta, x = model.input_features(self.rgb)
        prior = model.guidance(x, hvi, beta)
        self.assertEqual(prior.beta.shape, (2, 1, 5*7))
        self.assertEqual(prior.parallel.shape, (2, 2, 6, 8))
        torch.testing.assert_close(prior.beta, beta.flatten(1).unsqueeze(2).expand_as(prior.beta),
                                   rtol=0., atol=1.e-5)
        model.axis.score[-1].bias[0] = 2.
        learned = model.guidance(x, hvi, beta)
        self.assertGreater((learned.beta - prior.beta).abs().max().item(), .001)
        self.assertTrue(((learned.beta >= 0.) & (learned.beta <= 1.)).all())
        torch.testing.assert_close(model.input_features(x)[0], hvi)
        model.structure_axis = 'global'
        global_guide = model.guidance(x, hvi, beta)
        torch.testing.assert_close(global_guide.beta, prior.beta)
        torch.testing.assert_close(global_guide.parallel + global_guide.residual,
                                   learned.parallel + learned.residual)

    @torch.no_grad()
    def test_branch_controls_and_ablation_diagnostics(self):
        for module, cls in [STRUCTURE, RESPONSE]:
            net, _ = setup_model(module, cls)
            if module is bg_local_structure:
                torch.nn.init.normal_(net.query_shift.weight)
                torch.nn.init.normal_(net.kv_shift.weight)
            hvi, _, beta, rgb = net.input_features(self.rgb)
            hv, light = torch.randn(2, 2, 72, 6, 8)
            ref = net.quarter_encoder(hv, light, hvi)
            for br in ['both', 'hv', 'i']:
                if module is bg_local_structure:
                    net.structure_branch = br
                    got = net.exchange_structure(hv, light, hvi, guide=net.guidance(rgb, hvi, beta))
                else:
                    net.response_branch = br
                    got = net.exchange_response(hv, light, hvi, weight=net.guidance(hvi, rgb)[1])
                torch.testing.assert_close(got[:2], ref[:2])
                self.assertEqual(torch.equal(ref[2], got[2]), br == 'i')
                self.assertEqual(torch.equal(ref[3], got[3]), br == 'hv')
            x = self.rgb[:1, :, :21, :29]
            row = bg_local_analysis.analyze_image(net.eval(), x, x)
            self.assertIn('local_delta_abs' if module is bg_local_structure else 'response_std', row)

    def test_dark_inputs_and_fixed_coordinate(self):
        for module, cls in [STRUCTURE, RESPONSE]:
            net, _ = setup_model(module, cls, '--beta-mode', 'fixed', '--fixed-beta', '1')
            rgb = torch.zeros(2, 3, 16, 16)
            rgb[1] = .02
            pred = net(rgb)
            self.assertTrue(pred.isfinite().all())
            pred.mean().backward()
            for n, p in net.named_parameters():
                if p.grad is not None:
                    self.assertTrue(p.grad.isfinite().all(), n)
            if module is bg_local_structure:
                hvi, _, beta, x = net.input_features(rgb)
                loc = net.guidance(x, hvi, beta)
                torch.testing.assert_close(loc.beta, torch.ones_like(loc.beta))
                self.assertIsNone(net.axis.score[-1].weight.grad)

    def test_invalid_auxiliary_settings_fail_early(self):
        for option in [['--structure-weight', '-1'], ['--structure-temperature', '0'],
                       ['--structure-temperature', 'inf'], ['--structure-weight', 'nan']]:
            with self.assertRaises(ValueError):
                setup_model(*STRUCTURE, *option)


if __name__ == '__main__':
    unittest.main()
