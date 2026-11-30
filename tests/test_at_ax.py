"""Check the model budget and the identities used by the AF-wide backbone experiments."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.aa import sample_exposure
from experiments.af_backbone import AFBackbone
from experiments.af_wide import WideResidualCIDNet
from experiments.at import ProgressiveCIDNet
from experiments.au import RegionalCIDNet
from experiments.av import LiftingCIDNet, LiftingSkip
from experiments.aw import OrderedColorCIDNet
from experiments.ax import ExposureFieldCIDNet, FieldPairs, remove_local_mean


class AFBackboneTests(unittest.TestCase):
    def test_budget_and_non_square_forward(self):
        image = torch.rand(2, 3, 24, 40)
        for model_type, expected in ((ProgressiveCIDNet, 2376727), (RegionalCIDNet, 2291482),
                                     (LiftingCIDNet, 2290467), (OrderedColorCIDNet, 2308651),
                                     (ExposureFieldCIDNet, 2401267)):
            with self.subTest(model=model_type.__name__), torch.no_grad():
                model = model_type()
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
                output = model(image)
                self.assertEqual(output.shape, image.shape)
                self.assertTrue(torch.isfinite(output).all())

    def test_shared_stages_and_region_controls_reproduce_af_wide(self):
        image = torch.rand(2, 3, 32, 40)
        original = WideResidualCIDNet()
        # Exercise both correction heads, which otherwise start at zero.
        with torch.no_grad():
            original.coarse[-1].weight.normal_(std=0.02)
            original.fine[-1].weight.normal_(std=0.02)
            reference = original(image)
            stages = AFBackbone()
            stages.load_state_dict(original.state_dict())
            torch.testing.assert_close(stages(image), reference, rtol=0, atol=0)
            regional = RegionalCIDNet()
            regional.load_state_dict(original.state_dict(), strict=False)
            for mode in ('links', 'uniform'):
                regional.region_mode = mode
                torch.testing.assert_close(regional(image), reference, rtol=2e-5, atol=2e-6)

    def test_lifting_round_trip_with_learned_nonzero_weights(self):
        module = LiftingSkip().double()
        features = torch.randn(2, 36, 12, 16, dtype=torch.double, requires_grad=True)
        restored = module.synthesize(*module.analyze(features))
        torch.testing.assert_close(restored, features)
        restored.sum().backward()
        torch.testing.assert_close(features.grad, torch.ones_like(features))

    def test_hvi_transport_and_near_black_identity(self):
        model = OrderedColorCIDNet()
        light = torch.tensor([0., 0.05, 0.2, 0.6]).view(1, 1, 1, 4)
        color = torch.tensor([0., 0.12, 0.25, 0.31]).view_as(light).expand(-1, 2, -1, -1)
        torch.testing.assert_close(model.transport(color, light, light), color)
        new_light = (light + 0.15).requires_grad_()
        moved = model.transport(color, light, new_light)
        def radius(x):
            return (torch.sin(x * (torch.pi / 2)) + 1e-8).pow(model.trans.density_k)
        torch.testing.assert_close((moved / radius(new_light))[..., 1:],
                                   (color / radius(light))[..., 1:])
        moved.sum().backward()
        self.assertTrue(torch.isfinite(new_light.grad).all())

    def test_exposure_target_uses_full_frame_and_aligned_crop(self):
        # Alternating colors keep max RGB constant while the dominant channel changes.
        low = torch.zeros(3, 64, 64)
        low[0, :, ::2] = low[1, :, 1::2] = 0.2
        gt = low + torch.linspace(0, 0.4, 64).reshape(1, 64, 1)
        with patch('experiments.aa.Pairs.__init__', return_value=None):
            dataset = FieldPairs(SimpleNamespace(train_dir=None, crop=24, context_mode='aligned'))
        with patch('experiments.aa.Pairs.__getitem__', return_value=(low, gt)), \
                patch('experiments.aa.random.randint', side_effect=[7, 20]), \
                patch('experiments.aa.random.random', side_effect=[0., 0.]):
            low_crop, _, full_target, box, gt_crop = dataset[0]
        torch.testing.assert_close(sample_exposure(full_target[None], box[None], (24, 24))[0],
                                   gt_crop.amax(0, keepdim=True) - low_crop.amax(0, keepdim=True))
        torch.testing.assert_close(remove_local_mean(torch.ones_like(low_crop[None])),
                                   torch.zeros_like(low_crop[None]))


if __name__ == '__main__':
    unittest.main()
