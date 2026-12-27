import unittest

import cv2
import numpy as np
import torch

from experiments.bg_light_fixed import adapt_maps, gray_map, linear_luminance


class FixedPriorTest(unittest.TestCase):
    def test_gray_cv2_bgr_conversion_and_rounding(self):
        rgb = np.random.default_rng(80).integers(0, 255, (16, 24, 3), dtype=np.uint8)
        expected = cv2.decolor(rgb[..., ::-1].copy())[0]
        self.assertGreater(expected.max(), expected.min())
        x = (torch.from_numpy(rgb).permute(2, 0, 1).double() + .1) / 255
        gray = gray_map(x[None])
        self.assertEqual(gray.shape, (1, 1, 16, 24))
        torch.testing.assert_close(gray[0, 0], torch.from_numpy(expected).double() / 255)

    def test_black_gray_and_tiny_images(self):
        for h, w in [(1, 1), (2, 3), (8, 8)]:
            batch = torch.zeros(2, 3, h, w, dtype=torch.float16)
            batch[1].fill_(.2)
            torch.testing.assert_close(gray_map(batch), batch[:, :1])
            maps = adapt_maps(batch)
            self.assertEqual(maps.dtype, batch.dtype)
            self.assertTrue(torch.isfinite(maps).all())
            self.assertFalse(maps[0].any())
            torch.testing.assert_close(maps[1], maps[1, 0:1].expand_as(maps[1]))

    def test_independent_of_batch_and_repeatable(self):
        x = torch.rand(2, 3, 16, 24, generator=torch.Generator().manual_seed(42))
        for descriptor in (gray_map, adapt_maps):
            out = descriptor(x)
            self.assertTrue(((out >= 0.) & (out <= 1.)).all())
            torch.testing.assert_close(out, descriptor(x))
            torch.testing.assert_close(out[:1], descriptor(x[:1]))
            torch.testing.assert_close(out, descriptor(x.flip(0)).flip(0))

    def test_linear_light_and_three_separate_surrounds(self):
        rgb = np.random.default_rng(2).random((19, 32, 3), dtype=np.float32)
        rgb[0] = [.01, .02, .03]
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        y = linear @ np.array([.2126729, .7151522, .072175], dtype=np.float32)
        torch.testing.assert_close(linear_luminance(x)[0, 0], torch.from_numpy(y))
        backgrounds = [cv2.GaussianBlur(y, (0, 0), sigma) for sigma in (2., 10.)] + [y.mean()]
        expected = np.stack([y / (y + b + .00030353) for b in backgrounds])
        torch.testing.assert_close(adapt_maps(x)[0], torch.from_numpy(expected), rtol=1e-5, atol=1e-6)
