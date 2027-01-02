"""Check all three low-band readouts with a nonzero fine head and from scratch."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_hue_fine as fine, bg_light_prior, runner
from experiments.hue_region import change_cues, expand, region


def reconstruction(model, out, target):
    return (F.l1_loss(out, target),)


class FineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.low = torch.rand(2, 3, 24, 40) * .25
        self.low[0, :, :3] = 0
        self.low[1, :, :3] = .04
        self.base = bg_light_prior.LightPriorCIDNet('i2_hue_residual')
        with torch.no_grad():
            self.base.fine[-1].weight.normal_(std=.08)
            self.base.fusion[-1].weight.normal_(std=.02)

    def load(self, group):
        net = fine.HueFineCIDNet(group)
        ck = dict(variant='bg_light_prior', group='i2_hue_residual', model=self.base.state_dict())
        with patch.object(torch, 'load', return_value=ck):
            net.initialize_from_hue('base.pt')
        return net

    @torch.no_grad()
    def test_all_start_at_observed_quarter_band_control(self):
        hvi, stem, beta, x = self.base.input_features(self.low)
        _, *features = self.base.encode_stages(hvi, stem)
        c, _ = self.base.coarse_state(hvi, self.base.proposal(*features), beta, x)
        d = self.base.fine(torch.cat((hvi, c - hvi), 1))
        b = F.avg_pool2d(F.avg_pool2d(d, 2), 2)
        for _ in range(2):
            b = F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=False)
        expected = torch.cat((c[:, :2] + (d - .25 * b), c[:, 2:]), 1)
        self.assertGreater(b.abs().max().item(), .001)
        for g in fine.GROUPS:
            with self.subTest(group=g):
                net = self.load(g).eval()
                state, _ = net.fine_state(hvi, c, beta, x)
                torch.testing.assert_close(state, expected, atol=1e-7, rtol=0)
                for readout in ('learned', 'fixed075'):
                    net.readout = readout
                    torch.testing.assert_close(net(x), net.decode_color(expected, None))
                net.readout = 'original'
                torch.testing.assert_close(net(x), self.base(x), atol=0, rtol=0)
                self.assertIsNone(net._gain_stats)

    def test_frozen_base_and_trainable_calibration(self):
        for g in fine.GROUPS:
            with self.subTest(group=g):
                net = self.load(g)
                net.freeze_base()
                opt = torch.optim.Adam(net.parameters(), lr=.001)
                hvi = net.input_features(self.low)[0]
                c = .2 * torch.rand_like(hvi)
                args = SimpleNamespace(prior_weight=.01)
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    loss = bg_light_prior.backward(net, self.low, self.low.sqrt(), reconstruction, args)
                    self.assertTrue(torch.isfinite(loss))
                    opt.step()
                for k, p in net.named_parameters():
                    if k.startswith('calibration.'):
                        self.assertIsNotNone(p.grad, k)
                        self.assertTrue(torch.isfinite(p.grad).all(), k)
                        self.assertGreater(p.grad.abs().sum().item(), 0, k)
                    else:
                        self.assertIsNone(p.grad, k)
                stats = fine.after_epoch(net, args, 1)
                self.assertIn('gain_mean', stats)
                self.assertIsNone(net._gain_stats)
                net.eval()
                state, _ = net.fine_state(hvi, c, None, self.low)
                torch.testing.assert_close(state[:, 2:], c[:, 2:], rtol=0, atol=0)
                learned = net(self.low)
                net.readout = 'fixed075'
                self.assertFalse(torch.equal(learned, net(self.low)))
                net.readout = 'original'
                torch.testing.assert_close(net(self.low), self.base(self.low), atol=0, rtol=0)

    def test_from_scratch_gradients_and_shared_initialization(self):
        for g in fine.GROUPS:
            with self.subTest(group=g):
                torch.manual_seed(9)
                net = fine.HueFineCIDNet(g)
                torch.manual_seed(9)
                source = bg_light_prior.LightPriorCIDNet('i2_hue_residual')
                torch.testing.assert_close(net(self.low), source(self.low), rtol=0, atol=0)
                opt = torch.optim.Adam(net.parameters(), lr=1.e-4)
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    bg_light_prior.backward(net, self.low, self.low.sqrt(), reconstruction,
                                            SimpleNamespace(prior_weight=.01))
                    torch.nn.utils.clip_grad_norm_(net.parameters(), .01, error_if_nonfinite=True)
                    opt.step()
                self.assertIsNone(next(net.I_LCA5.parameters()).grad)
                for head in (net.coarse, net.fine, net.fusion, net.calibration):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()))

    def test_color_cues_and_neutral_inputs(self):
        hvi = torch.zeros(2, 3, 16, 24)
        c = hvi.clone()
        c[:, 2:] = .4
        d = torch.zeros_like(c[:, :2])
        z = change_cues(hvi, c, d, region(d), self.base.radius)
        self.assertTrue(torch.isfinite(z).all())
        # A uniform shift and a cancelling stripe have equal magnitude but
        # different regional coherence; different images cannot interact.
        d[:, 0] = .1
        d[1, 0, :, 1::2] *= -1
        z = change_cues(hvi, c, d, region(d), self.base.radius)
        self.assertGreater(z[0, -1].min(), .99)
        self.assertEqual(z[1, -1].max(), 0)
        self.assertEqual(expand(region(d[1:]), d.shape[-2:]).abs().max(), 0)

    def test_reject_invalid_training_modes(self):
        net = self.load('split')
        args = SimpleNamespace(command='train', readout='fixed075', calibration_only=False)
        with self.assertRaises(ValueError):
            fine.setup_run(net, args, {}, None)
        args = SimpleNamespace(command='train', readout='learned', calibration_only=True,
                               init_i2_hue=None, resume=False)
        with self.assertRaises(ValueError):
            fine.setup_run(net, args, {}, None)
        with self.assertRaises(ValueError):
            fine.HueFineCIDNet('frequency_chroma')


class DatasetAndLauncherTests(unittest.TestCase):
    def test_synthetic_pair_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for part, prefix in [('Low', 'low'), ('Normal', 'normal')]:
                (p/part).mkdir()
                (p/part/(prefix+'r000da54ft.png')).touch()
            self.assertEqual(len(runner.Pairs(p)), 1)
            (p/'Low'/'r000da54ft.png').touch()
            with self.assertRaises(ValueError):
                runner.Pairs(p)

    def test_three_groups_and_protocols(self):
        script = Path(__file__).resolve().parents[1]/'experiments/run_bg_hue_fine.sh'
        for ds,protocol in [('real','lolv2-real'), ('syn','plain'), ('v1','lolv1')]:
            p = subprocess.run(['bash', script, 'train', ds, 'data root', 'out', 'all',
                                '--init-i2-hue', 'my base.pt', '--calibration-only'],
                               check=True, text=True, capture_output=True, env=dict(os.environ, DRY_RUN='1'))
            jobs = [shlex.split(line) for line in p.stdout.splitlines()]
            self.assertEqual(len(jobs), len(fine.GROUPS))
            for cmd,group in zip(jobs, fine.GROUPS):
                self.assertIn('experiments.bg_hue_fine', cmd)
                self.assertTrue(cmd[cmd.index('--out')+1].endswith('/bg_hue_fine/'+group))
                self.assertEqual(cmd[cmd.index('--group')+1], group)
                self.assertEqual(cmd[cmd.index('--eval-protocol')+1], protocol)
                self.assertIn('--calibration-only', cmd)
                self.assertIn('my base.pt', cmd)


if __name__ == '__main__':
    unittest.main()
