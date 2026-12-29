"""Regression checks for the RGB-only DPCCA + I2 additive experiment."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from experiments import bg_relation, bg_sir_i2 as sir, runner
from net.LCA import I_LCA, HV_LCA


class SirI2Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(102)
        self.rgb = torch.rand(2, 3, 24, 32) * .25
        self.rgb[:, :, :2] = 0.
        self.rgb[:, :, 2:4] = .1

    def test_attention_is_grouped_by_channel(self):
        attention = sir.ChannelAttention(8, 2)
        x, guide = torch.rand(2, 2, 8, 6, 10)
        q = attention.query(x).flatten(2)
        k, v = attention.key_value(guide).flatten(2).chunk(2, dim=1)
        results = []
        for i in range(2):
            s = slice(i * 4, (i + 1) * 4)
            logits = F.normalize(q[:, s], dim=-1) @ F.normalize(k[:, s], dim=-1).transpose(1, 2)
            weights = (logits * attention.temperature[:, i] / 2).softmax(dim=-1)
            results.append(weights @ v[:, s])
        expected = attention.project(torch.cat(results, dim=1).reshape_as(x))
        torch.testing.assert_close(attention(x, guide), expected)

    def test_both_paths_read_incoming_features(self):
        block = sir.DPCCA(8, 2)
        hv, light = torch.randn(2, 2, 8, 6, 10)
        color, intensity = block(hv, light)
        features = hv + block.fca(hv, light)
        abr = block.hv_refine
        aligned = (features + abr.feature(features)) * (light + abr.guidance(light))
        torch.testing.assert_close(color, abr.project(aligned))
        x = light + block.cross(light, hv)
        x = x + block.revisit(x, light)
        torch.testing.assert_close(intensity, light + block.i_refine(x, hv))

    @torch.no_grad()
    def test_i2_coordinate_pair_and_two_channel_hv_stem(self):
        model = sir.SIRI2Net()
        hvi, stem, beta, low = model.input_features(self.rgb)
        self.assertIsNone(beta)
        self.assertIs(low, self.rgb)
        self.assertEqual(model.HVE_block0.in_channels, 2)
        r, g, b = low.split(1, dim=1)
        light = (.299 * r.square() + .587 * g.square() + .114 * b.square()).sqrt()
        torch.testing.assert_close(hvi[:, 2:], light)
        torch.testing.assert_close(stem, model.IE_block0(light))
        torch.testing.assert_close(model.decode_color(hvi, None), self.rgb, atol=1e-6, rtol=0)
        self.assertFalse(any(isinstance(m, (HV_LCA, I_LCA)) for m in model.modules()))
        # Both correction heads initially pass the DPCCA proposal through.
        proposal = model.propose(hvi, stem)
        torch.testing.assert_close(model(low), model.decode_color(hvi + proposal, None))

    def test_six_scales_and_all_trainable_paths(self):
        model = sir.SIRI2Net()
        sizes = []
        def record(module, args, result):
            sizes.append(tuple(result[0].shape[1:]))
        hooks = [m.register_forward_hook(record) for m in model.modules() if isinstance(m, sir.DPCCA)]
        out = model(self.rgb)
        for hook in hooks:
            hook.remove()
        encoder = [(16, 24, 32), (32, 12, 16), (64, 6, 8)]
        self.assertEqual(sizes, encoder + encoder[::-1])
        loss = F.l1_loss(out, self.rgb.sqrt())
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for m in (model.HVE_block0, model.IE_block0, model.coarse[-1], model.coarse_guide[-1], model.fine[-1]):
            self.assertGreater(m.weight.grad.abs().sum(), 0.)

    @torch.no_grad()
    def test_nonzero_heads_match_i2_additive_on_same_proposal(self):
        model = sir.SIRI2Net()
        reference = bg_relation.RelationCIDNet('i2_additive')
        for name in ('coarse', 'fine', 'coarse_guide'):
            head = getattr(model, name)
            nn.init.normal_(head[-1].weight, std=.02)
            getattr(reference, name).load_state_dict(head.state_dict())
        hvi, stem, beta, low = model.input_features(self.rgb)
        proposal = model.propose(hvi, stem)
        coarse, _ = model.coarse_state(hvi, proposal, beta, low)
        final, _ = model.fine_state(hvi, coarse, beta, low)
        self.assertFalse(torch.equal(coarse, hvi + proposal))
        self.assertFalse(torch.equal(coarse[:, :2], final[:, :2]))
        torch.testing.assert_close(coarse[:, 2:], final[:, 2:], rtol=0, atol=0)
        expected = reference.restore(hvi, proposal, beta, low).rgb
        torch.testing.assert_close(model(low), expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_direct_inference_handles_odd_sizes_and_reload(self):
        model = sir.SIRI2Net().eval()
        restored = sir.SIRI2Net().eval()
        restored.load_state_dict(model.state_dict())
        for x in (self.rgb[..., :19, :25], torch.zeros(1, 3, 8, 8)):
            pred = model(x)
            self.assertEqual(pred.shape, x.shape)
            self.assertTrue(torch.isfinite(pred).all())
            torch.testing.assert_close(pred, restored(x))

    def test_invalid_train_settings(self):
        args = SimpleNamespace(command='train', init='cidnet.pth', **runner.LOSS_DEFAULTS)
        with self.assertRaisesRegex(ValueError, 'different backbone'):
            sir.setup_run(None, args, {}, None)
        args.init = None
        args.perceptual_weight = args.ssim_weight = args.l1_weight = args.edge_weight = 0.
        with self.assertRaisesRegex(ValueError, 'reconstruction loss'):
            sir.setup_run(None, args, {}, None)


if __name__ == '__main__':
    unittest.main()
