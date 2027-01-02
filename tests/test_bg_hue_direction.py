"""CPU checks for directional I2 + Hue training, readout and supervision."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_hue_direction as run, bg_light_prior
from experiments.hue_direction import (ActionTargets, DirectionHeads, Evidence, evidence,
                                       sat_map, split_directions)
from experiments.hue_region import expand, region


def objective(model, rgb, gt):
    return (F.l1_loss(rgb, gt),)


class DirectionTests(unittest.TestCase):
    def test_image_trigger_local_strength_and_neutral_input(self):
        # Equal saturation drop, but only image 0 has trustworthy support.
        coarse = torch.tensor([.8, .4, .4]).view(1, 3, 1, 1).expand(3, 3, 16, 24)
        candidate = torch.tensor([.8, .6, .6]).view(1, 3, 1, 1).expand_as(coarse)
        low = torch.tensor([[.2, .02, .02], [.2, .15, .15], [0., 0., 0.]])
        low = low[:, :, None, None].expand_as(coarse).requires_grad_()
        cues = evidence(low, coarse, candidate)
        active, amount = cues.protection()
        self.assertEqual(active.flatten().tolist(), [True, False, False])
        self.assertFalse(amount.requires_grad)
        self.assertTrue(torch.isfinite(amount).all())
        self.assertGreater(float(amount[0].min()), .5)
        torch.testing.assert_close(amount[1:], torch.zeros_like(amount[1:]))
        one = evidence(low[:1], coarse[:1], candidate[:1]).protection()[1]
        torch.testing.assert_close(amount[:1], one)
        # Exactly half faded is insufficient, as is a tie in weighted support.
        full = torch.ones(1, 1, 1, 2)
        tie = torch.tensor([[[[0., 1.]]]])
        for e in (Evidence(full, tie, full, full), Evidence(full, 0*full, tie, full)):
            self.assertFalse(e.protection()[0].any())

    def test_radial_projection_reversal_and_neutral_remainder(self):
        c = torch.zeros(1, 3, 8, 12)
        c[:, 0, :, :8] = .2
        band = torch.tensor([[[[.6, -.2, .1]], [[.3, -.1, .05]]]]).expand(-1, -1, 2, -1)
        parts = split_directions(c, band)
        torch.testing.assert_close(sum(parts[:3]), band)
        self.assertTrue((parts.outward[:, 0] >= 0).all())
        self.assertTrue((parts.inward[:, 0] <= 0).all())
        torch.testing.assert_close(parts.tangent[..., 2], band[..., 2])
        torch.testing.assert_close((band + parts.weaker())[0, 0, 0], torch.tensor([.3, -.1, .1]))
        torch.testing.assert_close((band + parts.reverse())[0, 0, 0], torch.tensor([-.2, .1, .1]))
        torch.testing.assert_close((band + parts.reverse())[:, 1], band[:, 1])
        blank = torch.zeros_like(band, requires_grad=True)
        zero = split_directions(c, blank)
        (blank + .08 * zero.weaker() + .02 * zero.reverse()).sum().backward()
        torch.testing.assert_close(blank.grad[0, 0, 0], torch.tensor([.93, .93, 1.]))

    def test_three_gains_are_independent(self):
        c = torch.zeros(1, 3, 8, 8)
        c[:, 0] = .3
        d = torch.tensor([[[[.1, -.1], [.1, -.1]], [[.2, .2], [.2, .2]]]])
        parts = split_directions(c, d)
        net = DirectionHeads()
        x = torch.rand(1, 15, 2, 2)
        change, gains = net(x, parts)
        torch.testing.assert_close(change, torch.zeros_like(d))
        torch.testing.assert_close(gains, torch.ones_like(gains))
        for k, head in enumerate(net.heads):
            with torch.no_grad():
                head[-1].bias.fill_(.7)
                change, gains = net(x, parts)
                torch.testing.assert_close(change, parts[k] * torch.tensor(.7).tanh())
                head[-1].bias.zero_()

    def test_teacher_uses_realized_saturation_and_ignores_ties(self):
        # Teacher choices are keep, half, reverse, and one uninformative region.
        s = torch.tensor([.2, .4, .6, .0]).repeat_interleave(8).expand(1, 1, 8, 32)
        target = torch.cat((torch.ones_like(s), 1-s, 1-s), 1).requires_grad_()
        choices = torch.tensor([.2, .4, .6]).view(1, 3, 1, 1).expand(1, 3, 1, 4).clone()
        choices[..., -1] = 0.
        logits = torch.zeros_like(choices, requires_grad=True)
        teacher = ActionTargets(logits, choices)
        label, active = teacher.labels(target)
        self.assertEqual(label.flatten().tolist(), [0, 1, 2, 0])
        self.assertEqual(active.flatten().tolist(), [True, True, True, False])
        loss, fraction = teacher.loss(target)
        self.assertEqual(fraction.item(), .75)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertEqual(logits.grad[..., -1].abs().sum().item(), 0)
        self.assertEqual(logits.grad.argmin(1).flatten().tolist()[:3], [0, 1, 2])
        empty = ActionTargets(logits, torch.ones_like(choices))
        self.assertEqual(empty.loss(target)[0].item(), 0)
        self.assertTrue(torch.isfinite(sat_map(torch.zeros_like(target))).all())


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.x = torch.rand(2, 3, 24, 40) * .3
        self.base = bg_light_prior.LightPriorCIDNet('i2_hue_residual')
        with torch.no_grad():
            self.base.fine[-1].weight.normal_(std=.1)
            self.base.fusion[-1].weight.normal_(std=.02)

    def load(self, name):
        net = run.HueDirectionCIDNet(name)
        ck = dict(variant=bg_light_prior.VARIANT, config={'group':'i2_hue_residual'},
                  model=self.base.state_dict())
        with patch.object(torch, 'load', return_value=ck):
            net.initialize_from_hue('source.pt')
        return net

    @torch.no_grad()
    def test_warm_readouts_and_no_teacher_at_eval(self):
        base = self.base.eval()(self.x)
        for g in run.GROUPS:
            with self.subTest(group=g):
                m = self.load(g).eval()
                h, stem, beta, low = m.input_features(self.x)
                _, *feats = m.encode_stages(h, stem)
                c, _ = m.coarse_state(h, m.proposal(*feats), beta, low)
                raw = m.fine(torch.cat((h, c-h), 1))
                state, labels = m.fine_state(h, c, beta, low)
                self.assertIsNone(labels)
                self.assertFalse(m.epoch_stats)
                torch.testing.assert_close(state[:, 2:], c[:, 2:], atol=0, rtol=0)
                out = m(self.x)
                torch.testing.assert_close(out, m.decode_color(state, None))
                if g == 'decompose':
                    torch.testing.assert_close(out, base, atol=0, rtol=0)
                if g == 'decision':
                    band = region(raw)
                    parts = split_directions(c, band)
                    expected = raw + expand(.08*parts.weaker()+.02*parts.reverse(), raw.shape[-2:])
                    torch.testing.assert_close(state[:, :2], c[:, :2] + expected)
                m.readout = 'original'
                torch.testing.assert_close(m(self.x), base, atol=0, rtol=0)
                m.readout = 'fixed075'
                expected = torch.cat((c[:, :2] + (raw - .25*expand(region(raw), raw.shape[-2:])), c[:, 2:]), 1)
                torch.testing.assert_close(m(self.x), m.decode_color(expected, None))
                m.readout = 'model'
                m.trans.alpha = .8
                m.trans.gated2 = True
                torch.testing.assert_close(m(self.x), out*.8)
                other = run.HueDirectionCIDNet(g)
                other.load_state_dict(m.state_dict(), strict=True)
                torch.testing.assert_close(other.eval()(self.x), out)

    def test_teacher_is_detached_and_can_be_disabled(self):
        model = self.load('decision').train()
        result = model.predict(*model.input_features(self.x))
        self.assertFalse(result.color.candidates.requires_grad)
        aux, active = result.color.loss(self.x.sqrt())
        self.assertGreater(active.item(), 0.)
        aux.backward()
        self.assertIsNone(model.fine[-1].weight.grad)
        self.assertGreater(model.direction.output.weight.grad.abs().sum().item(), 0)
        model.supervise_actions = False
        self.assertIsNone(model.predict(*model.input_features(self.x)).color)

    def test_scratch_optimizer_and_stats(self):
        options = SimpleNamespace(prior_weight=.01, decision_weight=.01)
        for group in run.GROUPS:
            with self.subTest(group=group):
                torch.manual_seed(41)
                m = run.HueDirectionCIDNet(group)
                torch.manual_seed(41)
                b = bg_light_prior.LightPriorCIDNet('i2_hue_residual')
                torch.testing.assert_close(m.eval()(self.x), b.eval()(self.x), atol=0, rtol=0)
                m.train()
                opt = torch.optim.Adam(m.parameters(), lr=.0003)
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    loss = run.backward(m, self.x, self.x.sqrt(), objective, options)
                    self.assertTrue(torch.isfinite(loss))
                    torch.nn.utils.clip_grad_norm_(m.parameters(), .01, error_if_nonfinite=True)
                    opt.step()
                stats = run.after_epoch(m, options, 1)
                self.assertIn('prior_loss', stats)
                self.assertTrue(set(run.FIELDS[group]) <= stats.keys())
                self.assertEqual('decision_loss' in stats, group == 'decision')
                self.assertFalse(m.epoch_stats)
                self.assertIsNone(next(m.I_LCA5.parameters()).grad)
                for head in [m.fine, m.coarse, m.fusion] + ([m.direction] if group!='protect' else []):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in head.parameters()))
                torch.testing.assert_close(m.eval()(torch.zeros_like(self.x)).isfinite().all(), torch.tensor(True))


if __name__ == '__main__':
    unittest.main()
