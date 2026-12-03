import unittest

import torch

from experiments import bg
from experiments.bg_upgrade import BGUpgrade


class BGUpgradeTest(unittest.TestCase):
    def test_directional_propagation_detects_stripes_hidden_to_bg(self):
        model = BGUpgrade(encoder=True)
        stripes = torch.tensor([0.02, 0.10]).repeat(8).view(1, 1, 1, 16).expand(1, 3, 16, 16)
        flat = torch.full_like(stripes, 0.06)
        a, b, evidence = model.half_evidence(stripes, 0.3)
        c, d, flat_evidence = model.half_evidence(flat, 0.3)
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)
        wx, wy = model.propagation_weights(a, b, evidence)
        fx, fy = model.propagation_weights(c, d, flat_evidence)
        self.assertTrue((wx < fx).all())
        torch.testing.assert_close(wy, fy)

    def test_separate_and_combined_modules_backpropagate(self):
        torch.manual_seed(42)
        rgb = 0.05 + torch.rand(2, 3, 24, 32) * 0.4
        baseline = bg.AgreementCIDNet()
        with torch.no_grad():
            baseline.coarse[-1].weight.normal_(std=0.01)
            baseline.fine[-1].weight.normal_(std=0.01)
            expected = baseline(rgb)
        for enc, dec, coarse in ((True, False, False), (False, True, False),
                                 (False, False, True), (True, True, True)):
            with self.subTest(encoder=enc, decoder=dec, coarse=coarse):
                model = BGUpgrade(encoder=enc, decoder=dec, coarse=coarse)
                missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
                self.assertFalse(unexpected)
                self.assertTrue(missing)
                self.assertLessEqual(sum(p.numel() for p in model.parameters()), 2_617_563)
                prediction = model(rgb)
                if not enc:
                    torch.testing.assert_close(prediction, expected, rtol=0, atol=0)
                prediction.mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))
                if enc:
                    self.assertGreater(model.direction_gain.grad.abs().sum().item(), 0.)
                if dec:
                    for scorer in model.skip_reliability:
                        self.assertGreater(scorer.score[-1].weight.grad.abs().sum().item(), 0.)
                if coarse:
                    self.assertGreater(model.exposure[-1].weight.grad.abs().sum().item(), 0.)

    def test_coarse_observation_ablation_keeps_state_inputs(self):
        model = BGUpgrade(coarse=True)
        rgb = torch.rand(1, 3, 16, 24)
        inputs = []
        handle = model.exposure.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        with torch.no_grad():
            model(rgb)
            model.blind_exposure = True
            model(rgb)
        handle.remove()
        torch.testing.assert_close(inputs[0][:, :3], inputs[1][:, :3], rtol=0, atol=0)
        self.assertGreater(inputs[0][:, 3:].count_nonzero().item(), 0)
        self.assertEqual(inputs[1][:, 3:].count_nonzero().item(), 0)
