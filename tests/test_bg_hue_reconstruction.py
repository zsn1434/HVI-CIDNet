"""End-to-end checks for the five i2_hue_residual variants."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments import bg_hue_reconstruction as bg, bg_light_prior
from experiments.hue_pyramid import MultiscaleExposure


def reconstruction(model, output, target):
    return F.l1_loss(output, target), output.new_zeros(())


class ReconstructionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        self.x = .3 * torch.rand(2, 3, 24, 40)
        self.x[:, :, :2] = 0
        self.x[:, :, 2:4] = .1

    @torch.no_grad()
    def test_initial_identity_with_nonzero_hue_and_corrections(self):
        source = bg_light_prior.LightPriorCIDNet(bg.BASE)
        for head in (source.coarse, source.fine, source.fusion):
            head[-1].weight.normal_(std=.01)
        ck = dict(variant='bg_light_prior', config=dict(group=bg.BASE), model=source.state_dict())
        for group in bg.GROUPS:
            with self.subTest(group=group):
                model = bg.ReconstructionCIDNet(group)
                with patch.object(torch, 'load', return_value=ck):
                    model.initialize_from_hue('base.pt')
                for gate in ('gated', 'gated2'):
                    for net in (model, source):
                        net.trans.gated = gate == 'gated'
                        net.trans.gated2 = gate == 'gated2'
                        net.trans.alpha = .8
                    torch.testing.assert_close(model(self.x), source(self.x), rtol=0, atol=0)

    def test_reject_invalid_or_incomplete_warm_start(self):
        model = bg.ReconstructionCIDNet('multiscale_exposure')
        ck = dict(variant='bg_light_prior', group='hue_residual', model={})
        with patch.object(torch, 'load', return_value=ck):
            with self.assertRaises(ValueError):
                model.initialize_from_hue('bad.pt')
            ck['group'] = bg.BASE
            with self.assertRaises(RuntimeError):
                model.initialize_from_hue('incomplete.pt')
        with self.assertRaises(ValueError):
            bg.ReconstructionCIDNet('hue_residual')

    def test_single_and_joint_arms_match(self):
        def build(group):
            torch.manual_seed(7)
            return bg.ReconstructionCIDNet(group)
        joint = build('exposure_chroma')
        for name, group in [('exposure', 'multiscale_exposure'), ('chroma', 'frequency_chroma')]:
            arm = getattr(build(group), name)
            torch.testing.assert_close(arm.state_dict(), getattr(joint, name).state_dict(), rtol=0, atol=0)

    def test_all_routes_learn_with_the_baseline_objective(self):
        for group in bg.GROUPS:
            with self.subTest(group=group):
                torch.manual_seed(17)
                net = bg.ReconstructionCIDNet(group)
                torch.manual_seed(17)
                base = bg_light_prior.LightPriorCIDNet(bg.BASE)
                args = SimpleNamespace(prior_weight=.01)
                with torch.no_grad():
                    torch.testing.assert_close(net(self.x), base(self.x), rtol=0, atol=0)
                optim = torch.optim.Adam(net.parameters(), lr=1e-4)
                for _ in range(2):
                    optim.zero_grad(set_to_none=True)
                    loss = bg_light_prior.backward(net, self.x, self.x.sqrt(), reconstruction, args)
                    self.assertTrue(torch.isfinite(loss))
                    torch.nn.utils.clip_grad_norm_(net.parameters(), .01, error_if_nonfinite=True)
                    optim.step()
                self.assertGreater(bg_light_prior.after_epoch(net, args, 1)['prior_loss'], 0)
                self.assertIsNone(next(net.I_LCA5.parameters()).grad)
                new = [(n, p) for n, p in net.named_parameters()
                       if n.startswith(('exposure.', 'chroma.', 'mapping.', 'progressive.'))]
                self.assertTrue(new)
                for name, p in new:
                    self.assertIsNotNone(p.grad, name)
                    self.assertGreater(p.grad.abs().sum().item(), 0, name)
                with torch.no_grad():
                    out = net(self.x)
                    self.assertTrue(torch.isfinite(out).all())
                    # Reload the same trained backbone without the added paths.
                    base.load_state_dict(net.state_dict(), strict=False)
                    self.assertFalse(torch.equal(out, base(self.x)))
                    if group == 'frequency_chroma':
                        inputs = net.input_features(self.x)
                        state = net.reconstruct(*inputs)
                        prop, _ = net.decoder_pyramid(*inputs[:2])
                        coarse, _ = net.coarse_state(inputs[0], prop, *inputs[2:])
                        torch.testing.assert_close(state[:, 2:], coarse[:, 2:], rtol=0, atol=0)

    @torch.no_grad()
    def test_only_deep_exposure_changes_the_mean_per_image(self):
        m = MultiscaleExposure()
        for stage in (m.deep, m.region, m.local):
            stage[-1].weight.normal_(std=.1)
        levels = tuple(tuple(torch.randn(2, channels, 24 // s, 40 // s) for _ in range(2))
                       for s, channels in ((8, 144), (4, 72), (2, 36)))
        inputs = (self.x[:, :1], self.x[:, 1:2], levels)
        deep, quarter, half = m.updates(*inputs)
        mean = deep.mean((-2, -1))
        self.assertGreater((mean[0] - mean[1]).abs().item(), 0)
        for scale in (quarter, half, m(*inputs)):
            torch.testing.assert_close(scale.mean((-2, -1)), mean, rtol=0, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
