"""Mechanism, initialization and full-model gradients for the four V4 experiments."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from experiments.bg_dual_structure import DualStructureCIDNet
from experiments.bg_hue import NoObservationCIDNet
from experiments.bg_v4_routes import GROUPS, HVAttention, RoutesCIDNet, SceneColor, diagonal_means, unit_hv
from net.LCA import CAB


class V4RoutesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(410)
        self.x = torch.rand(2, 3, 24, 40) * .4
        self.x[0, :, :4] = 0.

    @torch.no_grad()
    def test_each_route_starts_from_v4_without_changing_the_lca_wiring(self):
        base = DualStructureCIDNet()
        for head in (base.coarse, base.coarse_guide, base.fine, base.scalar_head, base.feature_head):
            head[-1].weight.normal_(std=.02)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'v4.pt'
            torch.save({'model': base.state_dict(), 'variant': 'bg_dual_structure'}, path)
            for group in GROUPS:
                with self.subTest(group=group):
                    model = RoutesCIDNet(group)
                    model.initialize(v4=path)
                    for i in range(1, 7):
                        hv = getattr(model, f'HV_LCA{i}').ffn
                        self.assertIsInstance(getattr(model, f'I_LCA{i}').ffn, CAB)
                        self.assertEqual(isinstance(hv, HVAttention), group != 'color')
                        if isinstance(hv, HVAttention):
                            self.assertEqual(hv.route, 'frequency' if group == 'frequency' else 'hv')
                    self.assertEqual(model.scene is not None, group in ('color', 'color_hv'))
                    for gated, gated2 in ((False, False), (False, True), (True, False)):
                        for net in (base, model):
                            net.trans.gated, net.trans.gated2, net.trans.alpha = gated, gated2, .8
                        torch.testing.assert_close(model(self.x), base(self.x), atol=1.e-6, rtol=0)

    def test_checkpoint_format_and_incomplete_base_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            model = RoutesCIDNet('color_hv')
            base = NoObservationCIDNet()
            torch.save(dict(model=base.state_dict(), variant='bg_hue', config={'group': 'i2_no_obs'}), path)
            model.initialize(no_obs=path)
            torch.testing.assert_close(model(self.x), base(self.x))
            with self.assertRaisesRegex(ValueError, 'bg_dual_structure'):
                model.initialize(v4=path)
            state = DualStructureCIDNet().state_dict()
            state.pop('HV_LCA2.ffn.temperature')
            torch.save(dict(model=state, variant='bg_dual_structure'), path)
            with self.assertRaisesRegex(RuntimeError, 'temperature'):
                model.initialize(v4=path)
        with self.assertRaises(ValueError):
            RoutesCIDNet('own')

    def test_diagonal_means_and_crossed_qk_keep_full_resolution_values(self):
        x = torch.tensor([[[[1., 2., 3.], [4., 8., 7.], [5., 6., 9.]]]])
        a, b = diagonal_means(x)
        torch.testing.assert_close(a, torch.tensor([[[[4.5, 5.], [5.5, 9.]]]]))
        torch.testing.assert_close(b, torch.tensor([[[[3., 5.], [5.5, 9.]]]]))
        block = HVAttention(CAB(4, 2, False), 'hv')
        q, k = torch.randn(2, 2, 4, 5, 7)
        qa, qb = diagonal_means(q)
        ka, kb = diagonal_means(k)

        def norm(x):
            return F.normalize(x.reshape(2, 2, 2, -1), dim=-1)

        expected = .5 * (norm(qa) @ norm(kb).transpose(-1, -2) + norm(qb) @ norm(ka).transpose(-1, -2))
        torch.testing.assert_close(block.alternate(q, k), expected)
        self.assertEqual(block(q, k).shape, q.shape)

    def test_frequency_branch_ignores_constant_offsets(self):
        block = HVAttention(CAB(4, 2, False), 'frequency')
        q, k = torch.randn(2, 2, 4, 5, 7)
        torch.testing.assert_close(block.alternate(q, k), block.alternate(q + .5, k - .5))
        self.assertEqual(block.alternate(q, torch.ones_like(k)).abs().max().item(), 0.)

    def test_scene_color_is_independent_across_batch_and_stronger_in_the_dark(self):
        scene = SceneColor()
        rgb = torch.full_like(self.x, .35, requires_grad=True)
        low = torch.full_like(rgb[:, :1], .4)
        low[..., :16] = .008
        dark, bright = (slice(None), slice(None), 8, 8), (slice(None), slice(None), 8, 30)
        cues, strength = scene.statistics(low, rgb)
        self.assertTrue(torch.isfinite(cues).all())
        torch.testing.assert_close(strength.mean((-2, -1)), torch.ones(2, 1))
        self.assertTrue((strength[dark] > strength[bright]).all())
        self.assertEqual(scene(low, rgb).count_nonzero().item(), 0)
        scene(low, rgb)[:, 0].mean().backward()
        self.assertGreater(scene.predict[-1].bias.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            scene.predict[-1].weight.normal_(std=.3)
            scene.predict[-1].bias[0].fill_(.6)
            delta = scene(low, rgb)
            self.assertGreater(delta[dark].norm().item(), delta[bright].norm().item())
            batch = scene(torch.cat((low, low)), torch.cat((rgb, self.x)))
            torch.testing.assert_close(batch[:2], delta)
            self.assertEqual(scene(low * 0, rgb * 0).count_nonzero().item(), 0)

    @torch.no_grad()
    def test_scene_update_precedes_fine_and_preserves_coarse_intensity(self):
        net = RoutesCIDNet('color')
        hvi = net.encode_color(self.x, None)
        rgb = net.decode_color(hvi, None, apply_gates=False)
        torch.testing.assert_close(unit_hv(rgb) * net.radius(hvi[:, 2:]), hvi[:, :2], atol=1.e-5, rtol=1.e-5)
        net.scene.predict[-1].bias[2] = .8
        seen = []
        net.fine.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
        out = net.correct(hvi, torch.zeros_like(hvi))
        self.assertTrue(torch.equal(out[:, 2:], hvi[:, 2:]))
        self.assertFalse(torch.equal(out[:, :2], hvi[:, :2]))
        self.assertEqual(seen[0][:, :3].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(seen[0][:, 3:], out))  # zero-initialized fine residual
        net.trans.gated = net.trans.gated2 = True
        net.trans.alpha = .8
        torch.testing.assert_close(net.correct(hvi, torch.zeros_like(hvi)), out)

    def test_full_training_has_finite_gradients_in_each_new_path(self):
        x = torch.cat((self.x, torch.zeros_like(self.x[:1])))
        for group in GROUPS:
            with self.subTest(group=group):
                model = RoutesCIDNet(group)
                opt = torch.optim.Adam(model.parameters(), lr=1.e-4)
                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    pred = model(x)
                    loss = F.l1_loss(pred, (x * 1.8).clamp_max(1.))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), .01, error_if_nonfinite=True)
                    for i in range(1, 7):
                        attn = getattr(model, f'HV_LCA{i}').ffn
                        if hasattr(attn, 'mix'):
                            self.assertGreater(attn.mix.grad.abs().sum().item(), 0.)
                    for param in (model.I_LCA2.ffn.temperature, model.HV_LCA2.ffn.temperature,
                                  model.coarse[-1].weight, model.fine[-1].weight):
                        self.assertGreater(param.grad.abs().sum().item(), 0.)
                    if model.scene is not None:
                        layer = model.scene.predict[0 if step else -1]
                        self.assertGreater(layer.weight.grad.abs().sum().item(), 0.)
                    opt.step()


if __name__ == '__main__':
    unittest.main()
