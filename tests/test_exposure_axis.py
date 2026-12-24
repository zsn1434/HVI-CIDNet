import unittest

import torch

from experiments.exposure_axis import axis_weights, coordinate_response, exposure_drift, intensity


class ExposureAxisTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(106)
        self.x, self.y = .1 + torch.rand(2, 2, 3, 4, 5, dtype=torch.float64, generator=rng)
        self.beta = torch.tensor([.2, .75], dtype=torch.float64).view(2, 1, 1, 1)

    def test_input_coordinate_is_p_but_gain_is_fixed_axis_projection(self):
        x, y = self.x, self.y
        w = axis_weights(x)
        input_i = intensity(x, w, self.beta, 'anchor')
        output_i = intensity(y, w, self.beta, 'anchor')
        self.assertEqual(input_i.shape, (2, 1, 4, 5))
        torch.testing.assert_close(input_i, intensity(x, w, None, 'p'), atol=0, rtol=0)
        torch.testing.assert_close(input_i, x.square().sum(1, True) / x.sum(1, True))
        torch.testing.assert_close(output_i / input_i, (x * y).sum(1, True) / x.square().sum(1, True))
        self.assertFalse(torch.allclose(output_i, intensity(y, w, None, 'p')))
        u = x / x.amax(1, True)
        v = y / y.amax(1, True)
        expected = (output_i / input_i).log() - (y.amax(1, True) / x.amax(1, True)).log()
        torch.testing.assert_close(exposure_drift(u, v, w), expected)
        torch.testing.assert_close(exposure_drift(u, u, w), torch.zeros_like(expected))

    def test_rolling_window_uses_valid_pixels_then_normalizes(self):
        x = self.x.clone()
        x[0] = 0.
        w = axis_weights(x, 3)
        torch.testing.assert_close(w.sum(1), torch.ones_like(x[:, 0]))
        torch.testing.assert_close(w[0], torch.full_like(w[0], 1/3))
        for row, col in [(0, 0), (1, 2), (3, 4)]:
            patch = x[1, :, max(0, row-1):row+2, max(0, col-1):col+2]
            torch.testing.assert_close(w[1, :, row, col], patch.sum((1, 2)) / patch.sum())
        for size in [0, -3, 2, 1.5]:
            with self.assertRaises(ValueError):
                axis_weights(x, size)

    def test_blend_log_derivative_and_inverse(self):
        w = axis_weights(self.x)
        y, b = self.y, self.beta.requires_grad_()
        peak = y.amax(1, keepdim=True)
        end = intensity(y, w, None, 'anchor')
        torch.testing.assert_close(intensity(y, w, 0., 'blend'), peak, atol=0, rtol=0)
        torch.testing.assert_close(intensity(y, w, 1., 'blend'), end, atol=0, rtol=0)
        actual = intensity(y, w, b, 'blend')
        torch.testing.assert_close(actual, peak.pow(1 - b) * end.pow(b))
        grad, = torch.autograd.grad(actual.log().sum(), b)
        torch.testing.assert_close(grad, coordinate_response(y, w, 'blend').sum((2, 3), True))
        for mode in ('p', 'anchor', 'blend'):
            ray = y / peak
            recovered = intensity(y, w, b, mode) * ray / intensity(ray, w, b, mode)
            torch.testing.assert_close(recovered, y)
        with self.assertRaises(ValueError):
            intensity(y, w, b, 'invalid')

    def test_black_and_disjoint_rays_have_finite_backward(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 0., 0.]], dtype=dtype)
            y = torch.tensor([[0., 0., 0.], [0., 0., 1.], [2.**-24, 0., 1.]], dtype=dtype)
            x, y = [a.T[None, :, None].requires_grad_() for a in (x, y)]
            w = axis_weights(x)
            b = torch.tensor(.2, dtype=dtype, requires_grad=True)
            torch.testing.assert_close(intensity(y, w, 0., 'blend'), y.amax(1, True).float())
            self.assertEqual(intensity(y, w, b, 'blend')[0, 0, 0, 1].item(), 0.)
            loss = exposure_drift(x, y, w).sum()
            for mode in ('p', 'anchor', 'blend'):
                s = coordinate_response(y, w, mode)
                self.assertEqual(s[0, 0, 0, 0].item(), 0.)
                loss = loss + s.sum() + intensity(y, w, b, mode).sum()
            self.assertTrue(loss.isfinite())
            loss.backward()
            for tensor in (x, y, b):
                self.assertTrue(tensor.grad.isfinite().all())

    def test_tiny_nonzero_overlap_retains_exact_blend_in_full_precision(self):
        for dtype in (torch.float32, torch.float64):
            w = torch.tensor([1., 0., 0.], dtype=dtype).view(1, 3, 1, 1)
            ray = torch.tensor([1.e-15, 0., 1.], dtype=dtype).view(1, 3, 1, 1)
            actual = intensity(ray, w, .2, 'blend')
            torch.testing.assert_close(actual, ray[:, :1].pow(.2), atol=0., rtol=1.e-6)


if __name__ == '__main__':
    unittest.main()
