"""Properties of the signed RGB decision and the training / evaluation paths."""
import os
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_hue_consistency as run
from experiments.bg_light_prior import LightPriorCIDNet
from experiments.hue_consistency import (CODE, Protection, color_ray, color_strength,
                                         redistribute, robust_step, scene_fraction)


class GeometryTests(unittest.TestCase):
    def test_scale_invariance_and_black(self):
        x = torch.rand(1, 3, 16, 16) * .15 + .01
        torch.testing.assert_close(color_ray(4*x), color_ray(x))
        torch.testing.assert_close(color_strength(4*x), color_strength(x))
        empty = torch.zeros_like(x)
        torch.testing.assert_close(color_ray(empty), torch.zeros(1, 3, 2, 2))
        for spatial in (True, False):
            b, a = Protection(spatial)(empty, empty[:, :1], empty, empty,
                                        torch.zeros(1, 1, 2, 2))
            self.assertEqual(b.item(), 0.)
            self.assertEqual(a.abs().sum().item(), 0.)

    def test_b_matches_average_least_squares(self):
        x = torch.tensor([.4, .2, .1])[None, :, None, None].expand(2, 3, 16, 16)
        gray = torch.full_like(x, .2)
        trust = torch.tensor([.3, 1.])[:, None, None, None].expand(2, 1, 2, 2)
        tau = torch.tensor(.01)
        b = scene_fraction(x, gray, x, trust, tau)
        d = color_strength(x[:, :, :1, :1])
        torch.testing.assert_close(b, trust[:, :, :1, :1] * d.square() / (d.square()+tau**2))

    def test_worst_case_solution_matches_grid(self):
        b = torch.tensor([.2, .5, .9, .7])
        dot = torch.tensor([.005, .021, .011, -.1])
        energy = torch.tensor([.01, .04, .1, .1])
        sensitivity = torch.tensor([.001, .03, .01, .01])
        t = robust_step(b, dot, sensitivity, energy, .1)
        self.assertEqual(t[1].item(), 0.)
        self.assertTrue(t[0] > 0 and t[2] < 0)
        u = torch.linspace(0, 1, 10001)[:, None] - b
        cost = (energy + CODE**2) * u.square() - 2*(dot-b*energy)*u + .2*sensitivity*u.abs()
        best = cost.argmin(0) / 10000 - b
        torch.testing.assert_close(t, best, atol=2.e-4, rtol=0)

    def test_conservation_abstention_and_no_cross_image_exchange(self):
        b = torch.tensor([.1, .65, .8])[:, None, None, None]
        q = torch.tensor([[.2, .1, -.1, .09], [-.4, -.5, 0., .15], [0., .1, .2, -.5]])[:, None, None]
        trust = torch.ones_like(q)
        trust[1, ..., 3] = 0.
        weight = torch.tensor([.1, .2, 0., .5]).expand_as(q)
        a = redistribute(b, q, weight, trust, torch.tensor(.95))
        self.assertTrue(((a>=0)&(a<=1)).all())
        self.assertTrue(((a-b)*q>=0).all())
        torch.testing.assert_close(((a-b)*weight).sum((2,3)), torch.zeros(3,1), atol=1.e-7, rtol=0)
        torch.testing.assert_close(a[:2], b[:2].expand_as(q[:2]))
        self.assertEqual(a[2,0,0,0], b[2,0,0,0])
        self.assertGreater(float(a[2].std()), .001)
        for i in range(3):
            z = redistribute(b[i], q[i], weight[i], trust[i], torch.tensor(.95))
            torch.testing.assert_close(z, a[i])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.x = torch.rand(2, 3, 24, 40) * .35
        self.gt = torch.rand_like(self.x)
        self.base = LightPriorCIDNet('i2_hue_residual')
        with torch.no_grad():
            self.base.fine[-1].weight.normal_(std=.1)
            self.base.fine[-1].bias.normal_(std=.01)

    def load(self, group, freeze=False):
        m = run.HueConsistencyCIDNet(group)
        opt = SimpleNamespace(command='train', init_i2_hue='test.pt', init=None, resume=False,
                              calibration_only=freeze, readout='model', prior_weight=.01, **run.runner.LOSS_DEFAULTS,
                              alpha=1., eval_protocol='lolv2-real')
        src = dict(variant='bg_light_prior', group='i2_hue_residual', model=self.base.state_dict())
        with patch.object(torch, 'load', return_value=src):
            run.setup_run(m, opt, vars(opt), None)
        return m, opt

    @torch.no_grad()
    def test_original_scene_and_gates(self):
        b, _ = self.load('scene_b')
        m, _ = self.load('consistent')
        b.eval(); m.eval(); self.base.eval()
        for name in ['gated', 'gated2']:
            for obj in [m,b,self.base]:
                obj.trans.gated = name == 'gated'
                obj.trans.gated2 = name == 'gated2'
                obj.trans.alpha = .8
            m.readout = 'original'
            torch.testing.assert_close(m(self.x), self.base(self.x))
            m.readout = 'scene'
            torch.testing.assert_close(m(self.x), b(self.x))
            for readout in ('model', 'no_margin', 'fixed075'):
                m.readout = readout
                pred = m(self.x)
                self.assertTrue(torch.isfinite(pred).all())
                torch.testing.assert_close(pred[:1], m(self.x[:1]), atol=2.e-5, rtol=2.e-5)
        self.assertFalse(m.epoch_stats)

    def test_synthesis_and_gradients(self):
        m, opt = self.load('consistent')
        h = m.encode_color(self.x,None)
        c = torch.cat((h[:,:2]*.8, h[:,2:]*2), 1)
        y, _ = m.fine_state(h,c,None,self.x)
        torch.testing.assert_close(c[:,2:],y[:,2:],atol=0,rtol=0)
        loss = run.backward(m, self.x, self.gt, lambda _,z,t:(F.l1_loss(z,t),), opt)
        self.assertTrue(torch.isfinite(loss))
        for tensor in (m.fine[-1].weight, m.prior.encoder[0].weight, m.coarse[-1].weight, *m.protection.parameters()):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertGreater(float(m.fine[-1].weight.grad.abs().sum()),0.)
        self.assertIn('protection_mean',run.after_epoch(m,opt,0))
        self.assertFalse(m.epoch_stats)

    def test_calibration_only_freeze_and_restore(self):
        for arm in run.GROUPS:
            m, opt = self.load(arm,True)
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),
                             1 if arm=='scene_b' else 3)
            loss = run.backward(m,self.x,self.gt,None,opt)
            self.assertTrue(torch.isfinite(loss))
            self.assertFalse(m.trans.gated or m.trans.gated2)
            for name, p in m.named_parameters():
                self.assertEqual(p.grad is not None,name.startswith('protection.'))

    def test_launcher(self):
        launcher = Path(__file__).resolve().parents[1]/'experiments/run_bg_hue_consistency.sh'
        for ds,proto in [('v1','lolv1'),('real','lolv2-real'),('syn','plain')]:
            result = subprocess.run(['bash',str(launcher),'train',ds,'/data path','/run path','all',
                                     '--init-i2-hue','/here/file.pt','--calibration-only'],
                                    env=dict(os.environ, DRY_RUN='1'),text=True,capture_output=True,check=True)
            commands = [shlex.split(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(commands),2)
            for cmd,group in zip(commands,run.GROUPS):
                self.assertEqual(cmd[2],'experiments.bg_hue_consistency')
                self.assertEqual(cmd[cmd.index('--group')+1],group)
                self.assertEqual(cmd[cmd.index('--eval-protocol')+1],proto)
                self.assertTrue(cmd[cmd.index('--out')+1].endswith('/bg_hue_consistency/'+group))
