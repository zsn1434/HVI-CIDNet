import argparse
import contextlib
import io
import unittest

import numpy as np
import torch

from experiments import hvi_quadratic as q9
from net.CIDNet import CIDNet


class CalibrationTest(unittest.TestCase):
    def test_masked_partial_blocks_match_explicit_least_squares(self):
        rng = np.random.default_rng(13)
        x, y = rng.integers(0, 251, size=(2, 13, 17, 3), dtype=np.uint8)
        x[:4, :4] = 0
        y[:, 6] = 255
        rows = []
        for i in range(0, 13, 8):
            for j in range(0, 17, 8):
                values = []
                def field(z):
                    a, b, c = z/z.max() - 1
                    return np.array([np.log(float(z.max())), a, b, c, a*a, b*b, c*c, a*b, b*c, a*c])
                for p, r in zip(x[i:i+8, j:j+8].reshape(-1, 3), y[i:i+8, j:j+8].reshape(-1, 3)):
                    if 4 <= p.max() <= 250 and 4 <= r.max() <= 250:
                        values.append(field(r) - field(p))
                if len(values) > 1:
                    rows.extend(values - np.mean(values, axis=0))
        z = np.asarray(rows)
        gram = q9.pair_gram(x, y)
        np.testing.assert_allclose(gram, z.T @ z / len(z), atol=1.e-12)
        ridge = 1.e-5
        design = np.vstack((z[:, 1:], np.eye(9) * np.sqrt(len(z)*ridge)))
        rhs = np.r_[-z[:, 0], np.zeros(9)]
        np.testing.assert_allclose(q9.fit_theta(gram, ridge), np.linalg.lstsq(design, rhs, rcond=None)[0],
                                   atol=1.e-10)

    def test_black_and_grey(self):
        x = np.full((9, 8, 3), 100, dtype=np.uint8)
        self.assertIsNone(q9.pair_gram(x*0, x))
        np.testing.assert_array_equal(q9.fit_theta(q9.pair_gram(x, 2*x), 1.e-5), np.zeros(9))
        with self.assertRaises(ValueError):
            q9.fit_theta(np.eye(10), 0.)

    def test_terms_and_holdout_do_not_reuse_held_out_labels(self):
        rng = np.random.default_rng(9)
        grams = np.stack([q9.pair_gram(*rng.integers(8, 239, size=(2, 16, 17, 3), dtype=np.uint8))
                          for _ in range(3)])
        report = q9.leave_one_out(grams, 1.e-5)
        for terms in (3, 6, 9):
            errors = []
            for i, gram in enumerate(grams):
                fit = q9.fit_theta(np.delete(grams, i, 0).mean(0), 1.e-5, terms)
                self.assertEqual(fit[terms:].sum(), 0.)
                v = np.r_[1., fit]
                errors.append(v @ gram @ v)
            self.assertAlmostEqual(report['mse'][str(terms)], np.mean(errors))
        self.assertIsNone(q9.leave_one_out(grams[:1], 1.e-5))


class QuadraticTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.m = q9.QuadraticCIDNet()
        self.m.theta0.copy_(torch.tensor([.126, .754, .374, .232, .419, .388, .044, -.247, .007]))
        self.x = torch.rand(2, 3, 24, 32)
        self.x[:, :, 0, 0] = 0
        self.x[:, :, 1, 0] = .5
        self.x[:, :, 2, 0] = torch.tensor([1., 1., 0.])

    def test_exact_polynomial_and_roundtrip_above_unit_intensity(self):
        m, x = self.m, self.x
        hvi = m.encode(x)
        self.assertGreater(float(hvi[0, 2, 2, 0]), 1.)
        peak = x.amax(1)
        abc = (x / peak[:, None].clamp_min(1.e-10) - 1).unbind(1)
        expected = peak * (torch.stack(q9.polynomial(*abc), -1) @ m.theta0).exp()
        torch.testing.assert_close(hvi[:, 2], expected)
        torch.testing.assert_close(m.output_color(hvi), x, rtol=1.e-5, atol=2.e-6)
        torch.testing.assert_close(m.encode(.5*x)[:, 2], hvi[:, 2]*.5)
        self.assertEqual(hvi[0, 2, 1, 0].item(), .5)
        self.assertTrue(torch.isfinite(m.output_color(torch.zeros_like(hvi))).all())

    def test_max_control_and_fixed_reference(self):
        m = self.m
        m.coordinate = 'max'
        torch.testing.assert_close(m.encode(self.x), m.trans.HVIT(self.x))
        ref = m.HVIT(self.x)
        m.coordinate = 'tune'
        with torch.no_grad():
            m.delta.fill_(2.)
        torch.testing.assert_close(m.HVIT(self.x), ref)
        self.assertFalse(torch.equal(m.encode(self.x), ref))
        base = CIDNet()
        missing = m.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(set(missing.missing_keys), {'theta0', 'delta', 'reference.density_k'})

    def test_freeze_gradient_bound_and_checkpoint(self):
        m = self.m
        config = dict(coordinate='tune', freeze_epochs=1, ridge=1.e-5, tune_radius=.05, eval_every=2)
        q9.configure(m, config)
        with contextlib.redirect_stdout(io.StringIO()):
            q9.before_epoch(m, argparse.Namespace(**config), 1)
            self.assertFalse(m.delta.requires_grad)
            q9.before_epoch(m, argparse.Namespace(**config), 2)
        m(self.x).square().mean().backward()
        self.assertTrue(m.delta.grad.isfinite().all())
        self.assertTrue((m.delta.grad.abs() > 0).all())
        with torch.no_grad():
            m.delta.fill_(100.)
        torch.testing.assert_close(m.theta(), m.theta0+.05)
        copy = q9.QuadraticCIDNet()
        copy.load_state_dict(m.state_dict())
        q9.configure(copy, config)
        with torch.no_grad():
            torch.testing.assert_close(m(self.x), copy(self.x))
        q9.configure(m, dict(config, coordinate='fixed'))
        self.assertFalse(m.delta.requires_grad)
        torch.testing.assert_close(m.theta(), m.theta0)
        q9.configure(m, dict(config, coordinate='scratch'))
        self.assertTrue(m.delta.requires_grad)

    def test_eval_protocol(self):
        m = self.m
        hvi = m.encode(self.x)
        m.trans.gated2 = True
        m.trans.alpha = .8
        torch.testing.assert_close(m.output_color(hvi), self.x*.8, atol=2.e-6, rtol=1.e-5)
        m.trans.gated2 = False
        m.trans.gated = True
        self.assertTrue(torch.isfinite(m.output_color(hvi)).all())

    def test_inactive_terms_receive_no_gradient(self):
        m = self.m
        for terms in (3, 6):
            q9.configure(m, dict(coordinate='scratch', terms=terms, freeze_epochs=0,
                                 ridge=1.e-5, tune_radius=.05))
            m.zero_grad(set_to_none=True)
            m.encode(self.x)[:, 2].sum().backward()
            self.assertTrue((m.delta.grad[:terms] != 0).all())
            self.assertTrue((m.delta.grad[terms:] == 0).all())


if __name__ == '__main__':
    unittest.main()
