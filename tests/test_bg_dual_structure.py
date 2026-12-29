"""V4 uses the original i2_no_obs coordinates and changes both full-resolution skips."""
from pathlib import Path
import tempfile
import unittest

import torch

from experiments import runner
from experiments.bg_dual_structure import DualStructureCIDNet, local_update, structure_maps
from experiments.bg_hue import NoObservationCIDNet


class TestDualStructure(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.rgb = torch.rand(2, 3, 16, 24) * .4
        self.rgb[..., :2, :] = 0
        self.rgb[..., 4:6, :] = .1

    def test_zero_start_matches_base_and_real_model_checkpoint_format(self):
        torch.manual_seed(20)
        base = NoObservationCIDNet()
        torch.manual_seed(20)
        model = DualStructureCIDNet()
        with torch.no_grad():
            self.assertTrue(torch.equal(base(self.rgb), model(self.rgb)))
            # Use active correction heads so a changed observation path cannot hide behind zeros.
            for head in (base.coarse, base.coarse_guide, base.fine):
                head[-1].weight.normal_(std=.01)
            ckpt = dict(variant='bg_hue', config=dict(group='i2_no_obs'), model=base.state_dict())
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'best.pt'
                torch.save(ckpt, path)
                model.initialize_from_no_obs(path)
                self.assertTrue(torch.equal(base(self.rgb), model(self.rgb)))

                # This group has identical keys but a different observation path.
                torch.save(dict(ckpt, config=dict(group='i2_additive')), path)
                with self.assertRaisesRegex(ValueError, 'i2_no_obs'):
                    model.initialize_from_no_obs(path)
                ckpt['model'].pop('trans.density_k')
                torch.save(ckpt, path)
                with self.assertRaisesRegex(RuntimeError, 'trans.density_k'):
                    model.initialize_from_no_obs(path)

    def test_compensation_cancels_only_radius_changes(self):
        i = torch.linspace(.001, .8, 24).view(1, 1, 1, 24).expand(1, 1, 16, 24)
        radius = DualStructureCIDNet().radius(i)
        color = torch.tensor([.25, -.5]).view(1, 2, 1, 1)
        hv = radius * color
        light, raw, comp = structure_maps(torch.cat((hv, i), 1), radius)
        for field in (light, raw, comp):
            self.assertEqual(field.shape, (1, 6, 16, 24))
        self.assertGreater(raw.abs().max().item(), .01)
        self.assertLess(comp.abs().max().item(), 1e-5)
        flipped = hv.clone()
        flipped[..., 12:] *= -1
        _, _, comp = structure_maps(torch.cat((flipped, i), 1), radius)
        self.assertGreater(comp[..., 11:13].abs().max().item(), .1)

    def test_center_per_image_and_black_region(self):
        x = torch.randn(3, 36, 16, 24).tanh()
        amp = torch.rand(3, 1, 16, 24)
        amp[0] = 0
        amp[1, :, :4] = 0
        delta = local_update(x, amp)
        self.assertTrue(torch.isfinite(delta).all())
        self.assertLess(delta.mean((-2, -1)).abs().max().item(), 1e-7)
        self.assertTrue((delta[0] == 0).all())
        self.assertTrue((delta[1, :, :4] == 0).all())
        bright = torch.ones(1, 1, 256, 256, dtype=torch.float16)
        self.assertTrue((local_update(bright, bright) == 0).all())

    def test_stems_receive_updates_in_encoder_and_skips_only(self):
        model = DualStructureCIDNet()
        with torch.no_grad():
            hvi0, i0, hv0 = model.input_features(self.rgb)
            for head in (model.scalar_head, model.feature_head):
                head[-1].weight.normal_(std=.25)
            seen = {}
            for name in ('IE_block0', 'IE_block1', 'HVE_block1', 'coarse', 'coarse_guide', 'fine'):
                def record(module, args, key=name):
                    seen[key] = args[0]
                getattr(model, name).register_forward_pre_hook(record)
            hvi, i, hv = model.input_features(self.rgb)
            self.assertTrue(torch.equal(hvi, hvi0))
            self.assertFalse(torch.equal(seen['IE_block0'], hvi[:, 2:]))
            self.assertFalse(torch.equal(i, i0))
            self.assertFalse(torch.equal(hv, hv0))
            stages = model.encode_stages(hvi, i, hv_stem=hv)
            self.assertIs(seen['IE_block1'], i)
            self.assertIs(seen['HVE_block1'], hv)
            self.assertIs(stages[-1][0], hv)
            self.assertIs(stages[-1][1], i)
            model.restoration_state(*stages)
            for name in ('coarse', 'coarse_guide', 'fine'):
                self.assertTrue((seen[name][:, :3] == 0).all())
                self.assertGreater(seen[name][:, 3:].abs().sum().item(), 0.)

    def test_end_to_end_updates_all_three_paths(self):
        model = DualStructureCIDNet()
        objective = runner.Objective(0., ssim_weight=0., edge_weight=0.)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        batch = torch.cat((self.rgb, torch.zeros_like(self.rgb[:1])))
        target = (2 * batch).clamp(0, 1)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = runner.standard_backward(model, batch, target, objective, None)
            self.assertTrue(torch.isfinite(loss))
            torch.nn.utils.clip_grad_norm_(model.parameters(), .01, error_if_nonfinite=True)
            for grad in (model.scalar_head[-1].weight.grad, *model.feature_head[-1].weight.grad.chunk(2)):
                self.assertGreater(grad.abs().sum().item(), 0.)
            if step:
                for head in (model.scalar_head, model.feature_head):
                    self.assertGreater(head[0].weight.grad.abs().sum().item(), 0.)
            optimizer.step()


if __name__ == '__main__':
    unittest.main()
