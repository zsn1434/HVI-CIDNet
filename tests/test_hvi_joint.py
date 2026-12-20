import argparse
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from experiments import exposure_graph as graph
from experiments import hvi_joint as joint
from experiments.runner import Objective


class GraphTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_share_is_linear_symmetric_and_constant_preserving(self):
        x = torch.randn(2, 10, 6, 7, dtype=torch.double)
        y = torch.randn_like(x)
        edges = graph.ExposureGraph().double()(x[:, :3])

        def apply(z):
            return graph.share(z, edges, 4, 1.)

        torch.testing.assert_close(apply(x + y), apply(x) + apply(y))
        torch.testing.assert_close((x * apply(y)).sum(), (apply(x) * y).sum())
        torch.testing.assert_close(apply(torch.ones_like(x)), torch.ones_like(x))
        torch.testing.assert_close(graph.share(x, tuple(0*w for w in edges), 4, 1.), x)
        impulse = torch.zeros_like(x)
        impulse[..., 0, 0] = 1
        self.assertEqual(apply(impulse)[..., -1, -1].abs().sum().item(), 0.)

    def test_invalid_pixels_excluded_with_correct_support(self):
        x = torch.full((1, 3, 7, 7), .1)
        y = 2*x
        y[..., 3, 3] = 1.
        x[..., 0, 0] = 0.
        m = graph.valid_centers(x, y, 2)
        self.assertFalse(m[0, 0, 0, 2])
        self.assertFalse(m[0, 0, 2, 4])
        self.assertTrue(m[0, 0, 1, 4])

    def test_coordinate_difference_and_pure_exposure_limit(self):
        x, y = .1 + .3*torch.rand(2, 2, 3, 8, 8, dtype=torch.double)
        theta = .03*torch.randn(9, dtype=x.dtype)
        columns = graph.calibration_columns(x, y)
        log_gain = columns[:, :1] + (columns[:, 1:]*theta[None, :, None, None]).sum(1, keepdim=True)
        expected = (joint.coordinate(y, theta)[0] / joint.coordinate(x, theta)[0]).log()
        torch.testing.assert_close(expected, log_gain)
        y = x * (1 + torch.rand_like(x[:, :1]))
        edges = graph.ExposureGraph().double()(x)
        gram = graph.residual_gram(graph.calibration_columns(x, y), graph.valid_centers(x, y), edges, 4, 1.)
        torch.testing.assert_close(graph.fit_coordinate(gram, theta, 1.e-5), theta, atol=1e-10, rtol=1e-9)

    def test_gram_ridge_and_gradients_match_independent_calculations(self):
        columns = torch.randn(2, 10, 4, 5, dtype=torch.double)
        valid = torch.ones_like(columns[:, :1], dtype=torch.bool)
        valid[1, :, :2] = False
        anchor = torch.randn(9, dtype=torch.double)
        h, v = torch.rand(2, 1, 4, 4, dtype=torch.double), torch.rand(2, 1, 3, 5, dtype=torch.double)

        def solve(factor):
            edges = (factor*h, v)
            gram = graph.residual_gram(columns, valid, edges, 4, 1.)
            return graph.fit_coordinate(gram, anchor, .01)

        factor = torch.tensor(.5, dtype=torch.double, requires_grad=True)
        residual = columns - graph.share(columns, (factor*h, v), 4, 1.)
        rows = torch.cat([r.permute(1, 2, 0)[m[0]] / (2*m.sum().double()).sqrt()
                          for r, m in zip(residual, valid)])
        lhs = torch.cat((rows[:, 1:], .1*torch.eye(9, dtype=rows.dtype)))
        rhs = torch.cat((-rows[:, 0], .1*anchor))
        torch.testing.assert_close(solve(factor), torch.linalg.lstsq(lhs, rhs).solution)
        self.assertTrue(torch.autograd.gradcheck(solve, (factor,)))


class JointTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(114)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        parser = argparse.ArgumentParser()
        joint.options(parser)
        args = self.args = parser.parse_args(['--calibration-count', '2', '--calibration-crop', '16',
                                            '--warmup-epochs', '1', '--finetune-epochs', '1',
                                            '--diagnose-every', '1'])
        args.epochs, args.crop, args.device = 3, 16, 'cpu'
        args.out = Path(self.tmp.name)
        args.train_dir, args.val_dir = args.out/'Train', None
        for sub in ('Low', 'Normal'):
            folder = args.train_dir / sub
            folder.mkdir(parents=True)
            for i in range(5):
                img = torch.randint(10, 210, (18, 20, 3), dtype=torch.uint8)
                Image.fromarray(img.numpy()).save(folder / f'{i}.png')
        self.training = joint.JointTraining()
        self.model = joint.JointCIDNet()
        joint.configure(self.model, vars(args))
        self.train = self.training.dataset(args)
        self.training.prepare(self.model, args)

    def test_support_disjoint_repeatable_and_rejects_overlap(self):
        t, args = self.training, self.args
        self.assertEqual(len(self.train), 3)
        ids = {entry['low'] for entry in t.metadata}
        self.assertTrue(ids.isdisjoint({x.name for x, y in self.train.pairs}))
        repeated = joint.JointTraining()
        digest = args.calibration_sha256
        repeated.dataset(args)
        self.assertEqual(repeated.metadata, t.metadata)
        self.assertEqual(digest, args.calibration_sha256)
        args.val_dir = args.train_dir
        with self.assertRaises(ValueError):
            repeated.dataset(args)

    def test_group_semantics_and_checkpoint_refresh(self):
        t, m, args = self.training, self.model, self.args
        t.before_epoch(m, args, 1)
        torch.testing.assert_close(t.solve(m, args), m.theta0)
        results = {}
        for args.group in joint.GROUPS:
            t.before_epoch(m, args, 2)
            theta = results[args.group] = t.solve(m, args)
            self.assertEqual(theta.requires_grad, args.group in ('g3', 'g4', 'g5'))
        torch.testing.assert_close(results['g1'], m.theta0)
        torch.testing.assert_close(results['g2'], results['g3'])
        self.assertGreater((results['g3'] - results['g4']).abs().max().item(), 1.e-6)
        self.assertIsNotNone(torch.autograd.grad(results['g5'].sum(), m.delta)[0])
        args.group = 'g3'
        t.before_epoch(m, args, 2)
        x, y = [v[None] for v in self.train[0]]
        objective = Objective(0., edge_weight=0., ssim_weight=0.)
        optimizer = torch.optim.Adam(m.parameters(), lr=.001)
        loss = t.backward(m, x, y, objective, args)
        self.assertTrue(torch.isfinite(loss))
        optimizer.step()
        record = t.after_epoch(m, args, 2)
        self.assertGreater(record['solve_grad_norm'], 0)
        self.assertGreater(record['direct_grad_norm'], 0)
        torch.testing.assert_close(m.fitted, t.solve(m, args))
        t.before_epoch(m, args, 3)
        self.assertFalse(any(p.requires_grad for p in m.graph.parameters()))
        copy = joint.JointCIDNet()
        copy.load_state_dict(m.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(copy(x), m(x))
            copy.trans.gated2, copy.trans.alpha = True, .8
            torch.testing.assert_close(copy(x), .8*m(x))

    def test_zero_head_identity_and_black_stability(self):
        m = self.model
        x = torch.rand(1, 3, 24, 32)*.8 + .1
        with torch.no_grad():
            m.ID_block0[-1].weight.zero_()
            m.HVD_block0[-1].weight.zero_()
            torch.testing.assert_close(m(x), x, rtol=1.e-5, atol=2.e-6)
        m(torch.zeros_like(x)).mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in m.parameters() if p.grad is not None))


if __name__ == '__main__':
    unittest.main()
