"""Band decomposition, baseline equivalence and trainability of FrequencyChroma."""
import unittest

import torch

from experiments.af_backbone import resize
from experiments.hue_frequency import FrequencyChroma, pyramid


class FrequencyChromaTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4981)
        self.module = FrequencyChroma()

    def inputs(self, h, w):
        quarter = ((h + 3) // 4, (w + 3) // 4)
        return [torch.randn(2, c, *size, requires_grad=True)
                for c, size in [(3, (h, w)), (3, (h, w)), (2, (h, w)),
                                (72, quarter), (72, quarter)]]

    def test_decomposition_and_initial_identity(self):
        for size in [(1, 1), (8, 8), (21, 33), (24, 40)]:
            with self.subTest(size=size):
                args = self.inputs(*size)
                low, mid, high = pyramid(args[1])
                half = resize(low, mid.shape[-2:]) + mid
                torch.testing.assert_close(resize(half, size) + high, args[1])
                delta = self.module(*args)
                self.assertEqual(delta.shape, args[2].shape)
                self.assertEqual(delta.count_nonzero().item(), 0)

    def test_high_band_cannot_invent_chroma_from_intensity_edges(self):
        with torch.no_grad():
            self.module.high[-1].weight.normal_()
            self.module.high[-1].bias.fill_(1.)
            args = self.inputs(24, 40)
            self.assertGreater(self.module(*args).abs().sum().item(), 0)
            args[1][:, :2].fill_(.25)
            args[2].zero_()
            self.assertEqual(self.module(*args).count_nonzero().item(), 0)

    def test_gradients_reach_all_bands_and_both_decoder_features(self):
        opt = torch.optim.Adam(self.module.parameters(), lr=1.e-3)
        for step in range(2):
            args = self.inputs(24, 40)
            opt.zero_grad(set_to_none=True)
            (self.module(*args) * torch.randn_like(args[2])).sum().backward()
            for stage in (self.module.low, self.module.mid, self.module.high):
                layer = stage[0 if step else -1]
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            if step:
                for tensor in args:
                    self.assertTrue(torch.isfinite(tensor.grad).all())
                    self.assertGreater(tensor.grad.abs().sum().item(), 0)
            opt.step()


if __name__ == '__main__':
    unittest.main()
