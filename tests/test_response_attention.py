import unittest

import torch
from torch.nn import functional as F

from experiments.response_attention import response_cab, response_statistics, response_weight
from net.LCA import CAB


class ResponseStatisticsTest(unittest.TestCase):
    def test_valid_neighborhoods_and_derivative(self):
        rng = torch.Generator().manual_seed(41)
        x, r = torch.rand(2, 2, 1, 4, 5, generator=rng, dtype=torch.float64)
        x = x - 12.
        stats = response_statistics(x, r)
        for i, j in [(0, 0), (1, 3), (3, 2)]:
            def center(t):
                patch = t[:, 0, max(i-1, 0):i+2, max(j-1, 0):j+2].flatten(1)
                return patch - patch.mean(1, keepdim=True)
            u, v = center(x), center(r)
            torch.testing.assert_close(stats.contrast[:, 0, i, j], u.std(1, unbiased=False))
            torch.testing.assert_close(stats.sensitivity[:, 0, i, j], v.std(1, unbiased=False))
            torch.testing.assert_close(stats.covariance[:, 0, i, j], (u * v).mean(1))
        eps = 1.e-4
        hi = response_statistics(x + eps * r, r).contrast.square()
        lo = response_statistics(x - eps * r, r).contrast.square()
        torch.testing.assert_close((hi - lo) / (2 * eps), 2 * stats.covariance)

    def test_joint_uses_signed_alignment_and_shuffle_preserves_histogram(self):
        x = torch.tensor([[[[1., 3., 4., 2.], [1., 1., 1., 2.]]]])
        pos = response_statistics(x, x)
        neg = response_statistics(x, -x)
        joint = response_weight(pos)
        torch.testing.assert_close(joint, response_weight(pos, 'product'))
        torch.testing.assert_close(joint, response_weight(neg, 'contrast'))
        torch.testing.assert_close(response_weight(neg), torch.zeros_like(joint))
        shifted = response_weight(pos, 'shuffle')
        self.assertFalse(torch.allclose(joint, shifted))
        torch.testing.assert_close(shifted.flatten().sort().values, joint.flatten().sort().values)
        torch.testing.assert_close(shifted, response_weight(pos, 'shuffle'))

    def test_uniform_dark_regions_have_zero_response_and_finite_gradients(self):
        for shape in [(1, 1, 1, 1), (2, 1, 5, 7)]:
            x = torch.full(shape, -13.81551, requires_grad=True)
            r = torch.full(shape, -.731, requires_grad=True)
            stats = response_statistics(x, r)
            for field in stats:
                torch.testing.assert_close(field, torch.zeros_like(field), atol=0., rtol=0.)
            response_weight(stats).sum().backward()
            for field in (x, r):
                self.assertTrue(field.grad.isfinite().all())


class ResponseCABTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        self.cab = CAB(8, 2, bias=False).double()
        self.x, self.y = torch.randn(2, 2, 8, 3, 5, dtype=torch.float64)

    def test_constant_weights_recover_original_cab_including_empty_groups(self):
        x, y = self.x, self.y
        weights = torch.cat([torch.full_like(x[:1, :1], p) for p in (0., 1., .36)])
        weights.requires_grad_()
        x, y = x[:1].expand(3, -1, -1, -1), y[:1].expand(3, -1, -1, -1)
        out = response_cab(self.cab, x, y, weights)
        torch.testing.assert_close(out, self.cab(x, y))
        out.square().sum().backward()
        self.assertTrue(weights.grad.isfinite().all())
        for p in self.cab.parameters():
            self.assertTrue(p.grad.isfinite().all())

    def test_nonuniform_mixing_matches_two_weighted_cosines(self):
        cab, x, y = self.cab, self.x, self.y
        weight = torch.rand_like(x[:, :1])
        weight[:, :, 0, :2] = torch.tensor([0., 1.])
        q = cab.q_dwconv(cab.q(x))
        k, v = cab.kv_dwconv(cab.kv(y)).chunk(2, dim=1)

        def branch(mask):
            def norm(z):
                return F.normalize((z * mask.sqrt()).reshape(2, 2, 4, 15), dim=-1)
            score = (norm(q) @ norm(k).transpose(-1, -2)) * cab.temperature
            return (score.softmax(-1) @ v.reshape(2, 2, 4, 15)).reshape_as(x)

        expected = cab.project_out(weight * branch(weight) + (1 - weight) * branch(1 - weight))
        actual = response_cab(cab, x, y, weight)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(torch.allclose(actual, cab(x, y)))

    def test_beta_reaches_attention_with_nonzero_gradients(self):
        log_m, response = self.x[:, :1], self.y[:, :1]
        beta = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
        weight = response_weight(response_statistics(log_m + beta * response, response))
        out = response_cab(self.cab, self.x, self.y, weight)
        out.square().sum().backward()
        for p in (beta, self.cab.temperature, self.cab.q.weight, self.cab.kv.weight):
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.abs().max().item(), 0.)

    def test_black_low_precision_features_are_safe(self):
        x = torch.zeros_like(self.x, dtype=torch.bfloat16, requires_grad=True)
        gate = response_weight(response_statistics(x[:, :1], x[:, 1:2]))
        out = response_cab(self.cab.bfloat16(), x, x, gate)
        self.assertEqual(out.dtype, x.dtype)
        out.float().sum().backward()
        self.assertTrue(x.grad.isfinite().all())

    def test_fp16_black_query_and_nonzero_keys_have_finite_backward(self):
        # Isolate the attention math without requiring half-precision CPU convolutions.
        class Duplicate(torch.nn.Module):
            def forward(self, x):
                return torch.cat((x, x), dim=1)

        cab = self.cab.half()
        cab.q = cab.q_dwconv = cab.kv_dwconv = cab.project_out = torch.nn.Identity()
        cab.kv = Duplicate()
        x = torch.zeros_like(self.x, dtype=torch.float16, requires_grad=True)
        y = torch.rand_like(x)
        gate = torch.full_like(x[:, :1], .7)
        response_cab(cab, x, y, gate).float().sum().backward()
        self.assertTrue(x.grad.isfinite().all())


if __name__ == '__main__':
    unittest.main()
