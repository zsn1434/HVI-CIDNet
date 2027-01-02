"""Checks for split chroma synthesis, directional selection and paired training."""
import os
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_hue_refine as run
from experiments.bg_hue_consistency import HueConsistencyCIDNet
from experiments.bg_light_prior import LightPriorCIDNet
from experiments.hue_refine import directional_gains, exposure_loss, scene_field, weighted_mean


class ReadoutTests(unittest.TestCase):
    def test_directional_bounds_and_identity(self):
        z = torch.tensor([-100., 0., 100.]).repeat(1, 3, 1, 1).requires_grad_()
        gains = directional_gains(z)
        for gain, bounds in zip(gains, [(.5, 1.5), (.25, 1.15), (.5, 1.5)]):
            torch.testing.assert_close(gain.flatten(), torch.tensor([bounds[0], 1., bounds[1]]))
        sum(g.sum() for g in gains).backward()
        self.assertTrue((z.grad[..., 1] > 0).all())

    def test_scene_budget_is_per_image_and_bounded(self):
        b = torch.tensor([0., .2, .75, 1.])[:, None, None, None]
        scores = torch.randn(4, 1, 5, 7, requires_grad=True)
        inward = torch.randn(4, 2, 5, 7)
        field = scene_field(b, scores, inward)
        self.assertTrue(((field >= 0.) & (field <= 1.)).all())
        torch.testing.assert_close(weighted_mean(field, inward), b)
        torch.testing.assert_close(scene_field(b, scores * 0, inward), b.expand_as(field))
        inactive = scene_field(b, scores, inward * 0)
        self.assertTrue(torch.isfinite(inactive).all())
        field.square().sum().backward()
        self.assertGreater(scores.grad.abs().sum().item(), 0.)

    def test_exposure_compares_low_frequency_with_detached_reference(self):
        x = torch.zeros(1, 1, 16, 8, requires_grad=True)
        y = torch.ones_like(x)
        y[..., 1::2] = -1.
        self.assertEqual(exposure_loss(x, y).item(), 0.)
        peer = torch.ones_like(x, requires_grad=True)
        exposure_loss(x, peer).backward()
        self.assertIsNone(peer.grad)
        self.assertTrue((x.grad < 0).all())


class RefineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.low = .25 * torch.rand(2, 3, 24, 40) + .01
        self.gt = torch.rand_like(self.low)
        self.base = LightPriorCIDNet('i2_hue_residual')
        with torch.no_grad():
            self.base.fine[-1].weight.normal_(std=.15)
            self.base.fine[-1].bias.normal_(std=.03)

    def load(self, group):
        model = run.HueRefineCIDNet(group)
        checkpoint = dict(variant='bg_light_prior', config={'group': 'i2_hue_residual'},
                          model=self.base.state_dict())
        with patch.object(torch, 'load', return_value=checkpoint):
            model.initialize_from_hue('base.pt')
        return model

    @torch.no_grad()
    def test_warm_start_and_same_checkpoint_readouts(self):
        for group in run.GROUPS:
            model = self.load(group).eval()
            reference = self.base.eval()
            if group == 'scene_selective':
                reference = HueConsistencyCIDNet('scene_b').eval()
                reference.load_state_dict(self.base.state_dict(), strict=False)
            for protocol in ('plain', 'lolv1', 'lolv2-real'):
                for net in (model, reference):
                    net.trans.gated = protocol == 'lolv1'
                    net.trans.gated2 = protocol == 'lolv2-real'
                    net.trans.alpha = .8 if net.trans.gated2 else 1.
                torch.testing.assert_close(model(self.low), reference(self.low), atol=2.e-6, rtol=2.e-5)
            for mode in run.READOUTS[group]:
                model.readout = mode
                output = model(self.low)
                self.assertTrue(torch.isfinite(output).all())
                torch.testing.assert_close(output[:1], model(self.low[:1]), atol=2.e-5, rtol=2.e-5)
                self.assertTrue(torch.isfinite(model(torch.zeros_like(self.low))).all())
            self.assertFalse(model.epoch_stats)

    def test_dual_parts_and_independent_gradients(self):
        m = self.load('dual_chroma')
        hvi, stem, beta, low = m.input_features(self.low)
        coarse, hv = m.coarse_features(hvi, stem, beta, low)
        deltas = []
        for mode in run.READOUTS[m.group]:
            m.readout = mode
            deltas.append(m.chroma_delta(hvi, coarse, low, hv))
        total, broad, texture = deltas
        torch.testing.assert_close(total, broad + texture)
        torch.testing.assert_close(texture.mean((-2, -1)), torch.zeros(2, 2), atol=1.e-6, rtol=0)
        self.assertNotEqual(m.fine[-1].weight.data_ptr(), m.dual.texture.weight.data_ptr())
        (total * torch.randn_like(total)).mean().backward()
        for p in (m.fine[-1].weight, m.dual.texture.weight, m.dual.area[-1].weight, m.dual.mix.weight):
            self.assertGreater(p.grad.abs().sum().item(), 0.)

    def test_scene_selector_gradient_with_nonzero_inward_proposal(self):
        m = self.load('scene_selective')
        low = torch.tensor([.24, .02, .03])[None, :, None, None].expand(1, 3, 16, 16)
        coarse = m.encode_color(low * 3, None)
        detail = -.32 * coarse[:, :2]
        inward = F.avg_pool2d(detail, 4)
        logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
        change = m.adjust_scene(low, coarse, detail, inward, logits)
        change[..., :2].sum().backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0.)
        self.assertGreater(m.protection.log_tau.grad.abs().item(), 0.)

    def test_training_statistics_and_peer_mask(self):
        args = SimpleNamespace(prior_weight=.01, exposure_weight=.1)
        peer = self.low.detach().clone().requires_grad_()
        with torch.no_grad():
            peer[0] *= .5
            peer[1] = float('nan')
        for group in run.GROUPS:
            m = self.load(group)
            inputs = [self.low]
            if group == 'exposure_consistency':
                inputs += [peer, torch.tensor([True, False])]
            loss = run.backward(m, *inputs, self.gt, lambda _, y, t: (F.l1_loss(y, t),), args)
            self.assertTrue(loss.isfinite())
            self.assertIsNone(peer.grad)
            for p in m.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())
            self.assertIsNotNone(m.coarse[-1].weight.grad)
            record = run.after_epoch(m, args, 1)
            self.assertIn('prior_loss', record)
            if group == 'exposure_consistency':
                self.assertEqual(record['pair_fraction'], .5)
                self.assertGreater(record['exposure_loss'], 0.)
            if group == 'selective_direction':
                self.assertGreater(m.selector.output.weight.grad.abs().sum().item(), 0.)
            self.assertFalse(m.epoch_stats)

    def test_launcher(self):
        launcher = Path(__file__).resolve().parents[1] / 'experiments/run_bg_hue_refine.sh'
        for ds, protocol in (('real', 'lolv2-real'), ('v1', 'lolv1'), ('syn', 'plain')):
            groups = [g for g in run.GROUPS if ds == 'real' or g != 'exposure_consistency']
            for action in ('train', 'eval', 'resume'):
                r = subprocess.run(['bash', str(launcher), action, ds, '/data path', '/out path', 'all'],
                                   capture_output=True, text=True, check=True,
                                   env=dict(os.environ, DRY_RUN='1', BG_SEED='34'))
                cmds = [shlex.split(line) for line in r.stdout.splitlines()]
                self.assertEqual([c[c.index('--group')+1] for c in cmds], groups)
                for c, group in zip(cmds, groups):
                    self.assertEqual(c[2], 'experiments.bg_hue_refine')
                    self.assertEqual(c[c.index('--eval-protocol')+1], protocol)
                    self.assertEqual('--gt-mean' in c, ds == 'v1')
                    path = c[c.index('--checkpoint' if action == 'eval' else '--out')+1]
                    self.assertIn(f'/{ds}/seed_34/bg_hue_refine/{group}', path)
