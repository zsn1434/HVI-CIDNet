"""Synthetic parity, retrieval isolation and training checks for the V4 color heads."""
import unittest
from unittest import mock

import torch
from torch.nn import functional as F

from experiments import bg_v4_chroma as chroma
from experiments.bg_dual_structure import DualStructureCIDNet


def two_exposures():
    """Four columns of brighter, unsaturated candidates below the dark query."""
    rgb = torch.tensor([.04, .03, .02]).view(1, 3, 1, 1).repeat(1, 1, 40, 40)
    rgb[:, :, 20:] *= 3
    return rgb


class TestChromaV4(unittest.TestCase):
    @torch.no_grad()
    def test_zero_init_matches_v4_even_with_active_correction_heads(self):
        torch.manual_seed(47)
        base = DualStructureCIDNet().eval()
        rgb = torch.cat((two_exposures(), torch.rand(1, 3, 40, 40) * .35))
        for group in ('own', 'A_max'):
            with self.subTest(group=group):
                torch.manual_seed(47)
                model = chroma.ChromaCIDNet(group).eval()
                self.assertEqual(sum(p.numel() for p in model.chroma.parameters()), 3715)
                self.assertTrue(torch.equal(model(rgb), base(rgb)))
        # Give all existing paths nonzero updates. An omitted skip, coarse or fine
        # residual can be invisible when the original model is newly initialized.
        for head in (base.scalar_head, base.feature_head, base.coarse, base.coarse_guide, base.fine):
            head[-1].weight.normal_(std=.025)
        expected = base(rgb)
        for group in ('own', 'A_max'):
            with self.subTest(group=group):
                model = chroma.ChromaCIDNet(group).eval()
                model.load_state_dict(base.state_dict(), strict=False)
                torch.testing.assert_close(model(rgb), expected, rtol=0, atol=1e-6)

    def test_own_skips_retrieval_and_uses_only_its_own_color(self):
        rgb = two_exposures()
        alternate = rgb.clone()
        alternate[:, :, 20:] = alternate[:, :, 20:].flip(1)
        with mock.patch.object(chroma, 'retrieve', side_effect=AssertionError('unexpected search')):
            x = chroma.chroma_maps(rgb, rgb, 'own')
            y = chroma.chroma_maps(rgb, alternate, 'own')
            torch.testing.assert_close(x[:, :, :2], y[:, :, :2])
            self.assertGreater((x[:, :, 2:] - y[:, :, 2:]).abs().max().item(), 0.)

    def test_dark_query_reads_distant_coarse_color_but_never_another_image(self):
        rgb = two_exposures()
        other = torch.full_like(rgb, .16)
        coarse = rgb.clone()
        coarse[:, :, 20:] = coarse[:, :, 20:].flip(1)
        x = chroma.chroma_maps(rgb, rgb, 'A_max')
        y = chroma.chroma_maps(rgb, coarse, 'A_max')
        self.assertGreater(x[:, -1, 0].min().item(), 0.)
        self.assertEqual(x[:, -1, 2:].count_nonzero().item(), 0)
        self.assertGreater((x[:, :-1, 0] - y[:, :-1, 0]).abs().max().item(), 0.)
        batch = chroma.chroma_maps(torch.cat((rgb, other)), torch.cat((coarse, other)), 'A_max')
        torch.testing.assert_close(batch[:1], y, rtol=1e-5, atol=1e-5)
        self.assertEqual(batch[1, -1].count_nonzero().item(), 0)

    def test_small_black_and_uniform_inputs_have_no_bright_matches(self):
        for h, w in ((1, 1), (7, 11), (24, 32), (40, 40)):
            with self.subTest(h=h, w=w):
                low = torch.tensor([0., .08, 1.]).view(3, 1, 1, 1).expand(-1, 3, h, w)
                maps = chroma.chroma_maps(low, low, 'A_max')
                self.assertEqual(maps.shape, (3, 16, (h+9)//10, (w+9)//10))
                self.assertTrue(torch.isfinite(maps).all())
                self.assertEqual(maps[:, -1].count_nonzero().item(), 0)

    def test_padding_matches_replicated_border(self):
        rgb = two_exposures()[..., :33, :36]
        padded = F.pad(rgb, (0, 4, 0, 7), mode='replicate')
        for group in ('own', 'A_max'):
            x = chroma.chroma_maps(rgb, rgb, group)
            y = chroma.chroma_maps(padded, padded, group)
            torch.testing.assert_close(x, y)

    def test_trainable_head_with_finite_gradients(self):
        rgb = two_exposures()
        rgb = torch.cat((rgb, torch.zeros_like(rgb)))
        target = (rgb * 5).clamp(0, 1)
        for group in ('own', 'A_max'):
            with self.subTest(group=group):
                torch.manual_seed(91)
                model = chroma.ChromaCIDNet(group).train()
                with torch.no_grad():
                    # Keep the synthetic dark query inside the valid decoding range.
                    model.coarse[-1].bias[2].fill_(.30)
                opt = torch.optim.Adam(model.parameters(), lr=1e-4)
                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    loss = F.l1_loss(model(rgb), target)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    self.assertGreater(model.chroma.cnn[-1].weight.grad.abs().sum().item(), 0.)
                    if step:
                        self.assertGreater(model.chroma.cnn[0].weight.grad.abs().sum().item(), 0.)
                    opt.step()


if __name__ == '__main__':
    unittest.main()
