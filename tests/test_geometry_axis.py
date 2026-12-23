import unittest

import torch

from experiments.geometry_axis import geometry_gate


class GeometryGateTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([-1., -1., 1., 1.]).view(1, 1, 4, 1)
        self.y = torch.tensor([-1., 1., -1., 1.]).view(1, 1, 4, 1)

    def test_angle_and_overlapping_windows(self):
        # Two adjacent windows have angles of 0 and 45 degrees.
        x = self.x.expand(-1, -1, -1, 2)
        y = torch.cat((self.x, self.x + self.y), dim=3)
        weight = geometry_gate(x, y, (2, 3))
        expected = torch.tensor([0., .25, .5]).view(1, 1, 1, 3).expand(1, 1, 2, 3)
        torch.testing.assert_close(weight, expected)
        torch.testing.assert_close(geometry_gate(100 * x, .01 * y, (2, 3)), expected)

    def test_identical_and_tiny_perturbation(self):
        torch.testing.assert_close(geometry_gate(self.x, self.y, (2, 2)), torch.ones(1, 1, 2, 2))
        x = self.x * .1337
        self.assertEqual(geometry_gate(x, x.clone(), (2, 2)).count_nonzero().item(), 0)
        # 1 - cos^2 rounded to fp32 would erase this small nonzero response.
        w = geometry_gate(self.x, self.x + 1.e-5 * self.y, (2, 2))
        self.assertAlmostEqual(w.mean().item(), 1.e-10, delta=1.e-12)

    def test_disabled_windows_are_finite_in_half_precision(self):
        a, b = self.x, self.y
        x = torch.cat((a, a, a, a, a * 0., a * 1.e-5)).half().requires_grad_()
        y = torch.cat((2 * a, -a, b - a, a * 0., b, a + b)).half().requires_grad_()
        w = geometry_gate(x, y, (2, 2))
        self.assertEqual(w.dtype, torch.float32)
        self.assertEqual(w.count_nonzero().item(), 0)
        w.sum().backward()
        for field in (x, y):
            self.assertTrue(field.grad.isfinite().all())
            self.assertEqual(field.grad.count_nonzero().item(), 0)

    def test_smooth_angles_gradcheck(self):
        x = self.x.double().requires_grad_()
        y = (self.x + .3 * self.y).double().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: geometry_gate(a, b, (2, 2)), (x, y)))

    def test_mismatched_window_shapes(self):
        with self.assertRaises(ValueError):
            geometry_gate(self.x, self.y.squeeze(1), (2, 2))
