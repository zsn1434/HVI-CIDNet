import unittest

import torch
from torch.nn import functional as F

from experiments.bg_texture import BGTexture
from experiments.bg_upgrade import BGUpgrade


class BGTextureTest(unittest.TestCase):
    def test_zero_mean_correction_and_separate_branches(self):
        torch.manual_seed(42)
        rgb = torch.rand(1, 3, 24, 32)
        shallow = torch.rand(1, 72, 12, 16)
        fused = torch.rand_like(shallow)
        for chroma in (False, True):
            with self.subTest(chroma=chroma):
                model = BGTexture(chroma=chroma)
                a, b, guidance = model.half_evidence(rgb, 0.3)
                disagreement = (a - b).abs()
                with torch.no_grad():
                    model.intensity_texture.strength.fill_(1.)
                    if chroma:
                        model.chroma_texture.strength.fill_(1.)
                result = model.refine_skip(shallow, fused, disagreement, guidance)
                correction = result - fused
                means = F.avg_pool2d(correction, 2)
                torch.testing.assert_close(means, torch.zeros_like(means), rtol=0, atol=1e-7)
                self.assertGreater(correction[:, 36:].abs().sum().item(), 0.)
                self.assertEqual(bool(correction[:, :36].count_nonzero()), chroma)
                constant_gap = model.refine_skip(fused + 0.25, fused, disagreement, guidance)
                torch.testing.assert_close(constant_gap, fused, rtol=0, atol=1e-7)

    def test_warm_start_identity_and_gradients(self):
        torch.manual_seed(42)
        base = BGUpgrade(encoder=True, decoder=True, coarse=True)
        rgb = 0.05 + torch.rand(2, 3, 24, 32) * 0.4
        expected = base(rgb).detach()
        for chroma in (False, True):
            with self.subTest(chroma=chroma):
                model = BGTexture(chroma=chroma)
                _, unexpected = model.load_state_dict(base.state_dict(), strict=False)
                self.assertFalse(unexpected)
                prediction = model(rgb)
                torch.testing.assert_close(prediction, expected, rtol=0, atol=0)
                prediction.square().mean().backward()
                self.assertGreater(model.intensity_texture.strength.grad.abs().item(), 0.)
                if chroma:
                    self.assertGreater(model.chroma_texture.strength.grad.abs().item(), 0.)
                with torch.no_grad():
                    model.intensity_texture.strength.fill_(0.5)
                    if chroma:
                        model.chroma_texture.strength.fill_(0.5)
                model.zero_grad()
                model(rgb).square().mean().backward()
                self.assertGreater(model.intensity_texture.gate[-1].weight.grad.abs().sum().item(), 0.)
                if chroma:
                    self.assertGreater(model.chroma_texture.gate[-1].weight.grad.abs().sum().item(), 0.)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))
                model.texture_enabled = False
                torch.testing.assert_close(model(rgb), expected, rtol=0, atol=0)
