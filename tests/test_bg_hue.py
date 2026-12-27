"""Matched observation removal and hue-conditioned restoration on CPU."""
import math
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from experiments import bg_hue, runner
from experiments.bg_hue_joint import hue_support, length, polar_update
from experiments.bg_unified import UnifiedCIDNet


def model(group):
    torch.manual_seed(44)
    return bg_hue.build_model(group)


def activate_heads(net):
    with torch.no_grad():
        for head in (net.coarse, net.coarse_guide, net.fine):
            head[-1].weight.normal_(std=.02)


class TestHueModels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20)
        self.low = torch.rand(2, 3, 16, 24) * .25
        self.low[..., :2, :] = 0.
        self.low[..., 3:5, :] = .1

    def test_exact_baseline_and_matching_initial_state(self):
        torch.manual_seed(44)
        original = UnifiedCIDNet('i2_additive')
        for group in ('i2_additive', 'i2_no_obs'):
            with self.subTest(group=group):
                net = model(group)
                torch.testing.assert_close(net.state_dict(), original.state_dict(), atol=0., rtol=0.)
                torch.testing.assert_close(net(self.low), original(self.low), atol=0., rtol=0.)
        with torch.no_grad():
            net = model('hue_joint')
            hvi, stem, cue = net.input_features(self.low)
            hvi0, stem0, _ = original.input_features(self.low)
            torch.testing.assert_close(hvi, hvi0)
            torch.testing.assert_close(stem, stem0)
            self.assertTrue(torch.all(cue.support[..., :2, :] == 0))
            self.assertTrue(torch.all(cue.light[..., 3:5, :] == .1))
            torch.testing.assert_close(net(self.low), original(self.low), rtol=1.e-4, atol=1.e-6)

    def test_no_observation_every_head_reads_only_current_state(self):
        net = model('i2_no_obs')
        activate_heads(net)
        seen = {}
        for name in ('coarse', 'coarse_guide', 'fine'):
            def record(module, args, key=name):
                seen[key] = args[0].detach()
            getattr(net, name).register_forward_pre_hook(record)
        obs = torch.rand_like(self.low, requires_grad=True)
        draft = torch.rand_like(obs, requires_grad=True)
        final = net.correct(obs, draft - obs)
        expected = F.avg_pool2d(torch.cat((torch.zeros_like(obs), draft), 1), 2)
        torch.testing.assert_close(seen['coarse'], expected)
        torch.testing.assert_close(seen['coarse_guide'], expected)
        torch.testing.assert_close(seen['fine'][:, :3], torch.zeros_like(obs))
        torch.testing.assert_close(seen['fine'][:, 5:], final[:, 2:])
        torch.testing.assert_close(seen['fine'][:, 3:5] + net.fine(seen['fine']), final[:, :2])
        # Same draft expressed on a different observation must produce the same corrected state.
        other = torch.rand_like(obs)
        torch.testing.assert_close(net.correct(other, draft - other), final)
        g_obs, g_draft = torch.autograd.grad(final.square().mean(), (obs, draft))
        self.assertEqual(g_obs.abs().max().item(), 0.)
        self.assertGreater(g_draft.abs().max().item(), 0.)

    def test_shared_comparison_and_relighting(self):
        net = model('hue_joint')
        calls = []
        net.prior.register_forward_hook(lambda mod, args, out: calls.append(out.shape))
        hvi, _, cue = net.input_features(self.low)
        exposure = .5 * hvi[:, 2:]
        ref = net.relight(cue, exposure)
        torch.testing.assert_close(net.decode_color(ref, None), self.low * .5)
        difference = net.compare_light(ref, cue)
        self.assertEqual(len(calls), 3)
        torch.testing.assert_close(difference, torch.zeros_like(difference))
        other = ref.clone()
        other[:, :2] *= -1.
        difference = net.compare_light(other, cue)
        self.assertGreater(difference.abs().mean().item(), 0.)
        net.trans.gated2 = net.trans.gated = True
        net.trans.alpha = .8
        torch.testing.assert_close(net.compare_light(other, cue), difference)
        difference.square().mean().backward()
        for layer in (net.prior.readout, net.prior.encoder[0]):
            self.assertGreater(layer.weight.grad.abs().max().item(), 0.)

    def test_local_hue_support_and_polar_axes(self):
        hv = torch.zeros(1, 2, 5, 5)
        hv[:, 0] = .3
        r = torch.full_like(hv[:, :1], .6)
        support = hue_support(hv, r)
        mixed = hv.clone()
        mixed[:, :, 2, 2] *= -1.
        self.assertLess(hue_support(mixed, r)[0, 0, 2, 2], support[0, 0, 2, 2])
        move = torch.zeros_like(hv)
        move[:, 0] = math.atanh(.5)
        turned = polar_update(hv, r, hv, move)
        torch.testing.assert_close(turned[:, 0], torch.zeros_like(hv[:, 0]))
        torch.testing.assert_close(turned[:, 1], hv[:, 0])
        move.zero_()
        move[:, 1] = math.atanh(.25)
        stronger = polar_update(hv, r, hv, move)
        torch.testing.assert_close(stronger, hv * 1.5)
        self.assertTrue((length(polar_update(10*hv, r, hv, move)) <= r+1.e-6).all())
        achromatic = torch.zeros_like(hv)
        torch.testing.assert_close(polar_update(achromatic, r, achromatic, move), achromatic)

    def test_previews_match_inside_gamut_and_zero_update_preserves_decoder(self):
        net = model('hue_joint')
        blue = torch.zeros_like(self.low)
        blue[:, 2] = .2
        _, _, cue = net.input_features(blue)
        neutral = torch.full_like(self.low, .6)
        draft = net.encode_color(neutral, None)
        ref, comparison = net.comparison_pair(draft, cue)
        torch.testing.assert_close(ref, blue * 5.)
        torch.testing.assert_close(net.intensity(ref), net.intensity(comparison))
        torch.testing.assert_close(comparison, torch.full_like(blue, .114 ** .5))
        # The coarse head may predict HV well outside the radius.
        draft[:, 0] = .9
        draft[:, 1] = .3
        draft[:, 2] = .02
        fine = net.fine_state(draft, cue)
        torch.testing.assert_close(fine[:, 2:], draft[:, 2:], atol=0., rtol=0.)
        for gate in (False, True):
            net.trans.gated = gate
            torch.testing.assert_close(net.decode_color(fine, None), net.decode_color(draft, None))

    def test_training_is_finite_and_updates_the_shared_prior(self):
        objective = runner.Objective(0., edge_weight=0, ssim_weight=0)
        args = SimpleNamespace(hue_weight=.01)
        target = torch.rand_like(self.low)
        for group in bg_hue.GROUPS:
            with self.subTest(group=group):
                net = model(group).train()
                opt = torch.optim.Adam(net.parameters(), lr=1.e-4)
                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    loss = bg_hue.backward(net, self.low, target, objective, args)
                    self.assertTrue(torch.isfinite(loss))
                    torch.nn.utils.clip_grad_norm_(net.parameters(), .01, error_if_nonfinite=True)
                    opt.step()
                stats = bg_hue.after_epoch(net, args, 2)
                if group == 'hue_joint':
                    self.assertGreater(stats['hue_loss'], 0.)
                    self.assertEqual(bg_hue.after_epoch(net, args, 2), {})
                    for p in (net.fusion[-1].weight, net.prior.encoder[0].weight,
                              net.coarse_guide[-1].weight, net.fine[-1].weight):
                        self.assertGreater(p.grad.abs().max().item(), 0.)
                else:
                    self.assertEqual(stats, {})
                result = net(torch.zeros_like(self.low))
                self.assertTrue(torch.isfinite(result).all())
                self.assertTrue(((result >= 0.) & (result <= 1.)).all())


if __name__ == '__main__':
    unittest.main()
