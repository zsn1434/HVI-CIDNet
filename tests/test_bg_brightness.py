import unittest

import torch

from experiments import ay, bg_brightness, bg_exposure_symmetric


class BrightnessTest(unittest.TestCase):
    def test_formulas_and_gradients_on_black_and_saturated_pixels(self):
        rgb = torch.tensor([[0., 0.6, 0.], [0., 0.4, 0.], [0., 0.1, 1.]], dtype=torch.float64)
        rgb = rgb[None, :, None, :].requires_grad_()
        beta = torch.tensor(0.3, dtype=rgb.dtype, requires_grad=True)
        peak = rgb.amax(1, keepdim=True)
        for order in bg_brightness.ORDERS:
            moment = ay.luma(rgb.pow(order)).pow(1. / order)
            for mode in bg_brightness.INTERPOLATIONS:
                with self.subTest(order=order, mode=mode):
                    fn = bg_brightness.interpolate_light
                    actual = fn(rgb, peak, beta, order, mode)
                    expected = ((1 - beta) * peak + beta * moment if mode == 'arithmetic'
                                else peak.pow(1 - beta) * moment.pow(beta))
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(fn(rgb, peak, beta.new_zeros(()), order, mode), peak)
                    torch.testing.assert_close(fn(rgb, peak, beta.new_ones(()), order, mode), moment)
                    for grad in torch.autograd.grad(actual.sum(), (rgb, beta), retain_graph=True):
                        self.assertTrue(grad.isfinite().all())

    def test_default_extended_coordinate_round_trips(self):
        model = bg_brightness.BrightnessCIDNet().eval()
        rgb = torch.rand(2, 3, 8, 8)
        rgb[:, :, 0, 0] = 0.
        rgb[:, :, 0, 1] = torch.tensor([0., 0., 1.])
        beta = torch.tensor([0.24, 0.83]).view(2, 1, 1, 1)
        with torch.inference_mode():
            state = model.encode_color(rgb, beta)
            torch.testing.assert_close(state[:, 2:], model.target_intensity(rgb, beta))
            torch.testing.assert_close(model.decode_color(state, beta), rgb, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(model.forward_with_beta(rgb, model.beta(ay.thumbnail(rgb))), model(rgb))

    def test_linear_y_matches_existing_bg_with_the_same_weights(self):
        original = bg_exposure_symmetric.SymmetricExposureCIDNet().eval()
        model = bg_brightness.BrightnessCIDNet().eval()
        model.load_state_dict(original.state_dict())
        model.interpolation, model.intensity_order = 'arithmetic', 1.
        rgb = torch.rand(2, 3, 24, 32)
        with torch.inference_mode():
            torch.testing.assert_close(model(rgb), original(rgb), atol=0., rtol=0.)

    def test_shuffle_uses_another_images_beta_and_preserves_the_distribution(self):
        class Model:
            beta_mode = 'image'

            @staticmethod
            def beta(image):
                return image.mean((1, 2, 3), keepdim=True)

        pairs = [(torch.full((3, 16, 16), index / 4), torch.zeros(3, 16, 16)) for index in range(4)]
        betas, sources = bg_brightness.shuffled_betas(Model(), pairs, 'cpu', 42)
        self.assertEqual(sorted(sources), list(range(4)))
        self.assertTrue(all(index != source for index, source in enumerate(sources)))
        torch.testing.assert_close(betas.flatten(), torch.tensor(sources) / 4)


if __name__ == '__main__':
    unittest.main()
