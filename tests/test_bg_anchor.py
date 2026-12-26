import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from experiments import ay, bg_anchor, bg_local, bg_local_response
from experiments.anchor_reference import (
    GROUPS, agree, color_reference, exposure_reference, rank, regions, scene_cdf, scene_rank, transport,
)
from experiments.runner import Objective


class ReferenceTest(unittest.TestCase):
    def test_scene_midrank_and_crop_context(self):
        x = torch.tensor([0., .25, .25, 1.]).view(1, 1, 2, 2).expand(-1, 3, -1, -1)
        y = torch.cat((x, 1 - x), 0)
        r = scene_rank(y)
        torch.testing.assert_close(r[0].flatten(), torch.tensor([-.375, 0., 0., .375]))
        torch.testing.assert_close(r[1], -r[0])
        torch.testing.assert_close(scene_rank(x), r[:1])
        # Changing GT must not affect the CDF or the input stem.
        pack = bg_anchor.AnchorCrops.pack
        crop = x[0, :, :1, :1]
        _, table, _ = pack(None, crop, crop, x[0], x[0], None)
        torch.testing.assert_close(table, pack(None, crop, 1 - crop, x[0], 1 - x[0], None)[1])
        torch.testing.assert_close(scene_rank(crop[None], table[None]), r[:1, :, :1, :1])
        self.assertFalse(torch.equal(scene_rank(crop[None]), r[:1, :, :1, :1]))

    def test_region_rank_ties_and_constant_exposure(self):
        x = torch.tensor([[[[.2, .1, .1, .5]]]])
        torch.testing.assert_close(rank(x), torch.tensor([[[[.625, .25, .25, .875]]]]))
        for n in (96, 256):
            lo = regions(torch.full((1, 3, n, n), .03))
            hi = regions(torch.full((1, 3, n, n), .3))
            for group in GROUPS:
                ref, gap = exposure_reference(group, lo, lo, hi, hi)
                torch.testing.assert_close(gap, torch.zeros_like(gap))
                torch.testing.assert_close(ref, lo)

    def test_quantile_transport_and_consensus(self):
        x = torch.arange(16.).view(1, 1, 4, 4)
        torch.testing.assert_close(transport(x, rank(-x)), 15 - x)
        torch.testing.assert_close(transport(x, rank(x)), x)
        a = torch.tensor([[[[.4, .4, -.5, 0.]]]])
        b = torch.tensor([[[[.1, -.4, -.6, .3]]]])
        torch.testing.assert_close(agree(a, b), torch.tensor([[[[.1, 0., -.5, 0.]]]]))
        v = torch.cat((a, b), 1)
        self.assertEqual(agree(v, -v).abs().max().item(), 0.)
        torch.testing.assert_close(agree(v, v), v)

    def test_chroma_no_support_and_exposure_invariance(self):
        torch.manual_seed(9)
        x = .5 * torch.rand(2, 3, 4, 4)
        black = torch.zeros_like(x)
        for group in GROUPS:
            for a, b in ((black, x), (x, black), (x, 1.5 * x)):
                torch.testing.assert_close(color_reference(group, a, b), black, atol=1e-5, rtol=0)
        red, green = black.clone(), black.clone()
        red[:, 0], green[:, 1] = .1, .3
        torch.testing.assert_close(color_reference('consensus', red, green), black)
        self.assertGreater(color_reference('relative', red, green).abs().sum().item(), 0.)

    def test_previews_are_local_to_the_sample(self):
        torch.manual_seed(17)
        x, p = torch.rand(2, 3, 6, 7), torch.rand(2, 3, 6, 7)
        for group in GROUPS:
            a = color_reference(group, x, p)
            torch.testing.assert_close(color_reference(group, x[:1], p[:1]), a[:1])
            torch.testing.assert_close(a.sum(1), torch.zeros_like(a[:, 0]), atol=1e-6, rtol=0)


class AnchorNetTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(117)
        self.x = .15 * torch.rand(2, 3, 32, 48)

    def test_i2_roundtrip_and_finite_black(self):
        model = bg_anchor.AnchorCIDNet().eval()
        hvi, stem, beta, _ = model.input_features(self.x)
        torch.testing.assert_close(hvi[:, 2:], ay.luma(self.x.square()).sqrt())
        torch.testing.assert_close(stem, model.IE_block0(hvi[:, 2:]))
        torch.testing.assert_close(model.decode_color(hvi, beta), self.x, atol=2.e-5, rtol=1.e-5)
        self.assertTrue(torch.isfinite(model(torch.zeros_like(self.x))).all())
        with self.assertRaises(ValueError):
            bg_anchor.AnchorCIDNet('off')

    def test_group_specific_cues_reach_both_heads(self):
        incoming = {}
        for group in GROUPS:
            model = bg_anchor.AnchorCIDNet(group).eval()
            if incoming:
                model.load_state_dict(shared)
            else:
                shared = model.state_dict()
            observed = {}
            for name in ('coarse_guide', 'fine'):
                def capture(module, args, name=name):
                    observed[name] = args[0].detach()
                getattr(model, name).register_forward_pre_hook(capture)
            with torch.no_grad():
                output = model(self.x)
            self.assertEqual(output.shape, self.x.shape)
            self.assertTrue(torch.isfinite(output).all())
            self.assertEqual(observed['coarse_guide'].shape[1], 7)
            self.assertEqual(observed['fine'].shape[1], 9)
            incoming[group] = observed
        for key, offset in [('coarse_guide', 0), ('fine', 6)]:
            for a, b in zip(GROUPS, GROUPS[1:]):
                self.assertFalse(torch.equal(incoming[a][key][:, offset:], incoming[b][key][:, offset:]))

    def test_response_checkpoint_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'best.pt'
            state = bg_local_response.ResponseLocalCIDNet().state_dict()
            torch.save(dict(variant='bg_local_response', model=state), path)
            model = bg_anchor.AnchorCIDNet('transport')
            args = SimpleNamespace(init_response=path)
            bg_anchor.initialize_response(model, args)
            for key, w in model.state_dict().items():
                if key == 'rank_stem.weight':
                    self.assertEqual(w.count_nonzero().item(), 0)
                elif key in ('coarse_guide.0.weight', 'fine.0.weight'):
                    torch.testing.assert_close(w[:, :6], state[key])
                    self.assertEqual(w[:, 6:].count_nonzero().item(), 0)
                else:
                    torch.testing.assert_close(w, state[key])
            torch.save(dict(variant='bg_scene', model=state), path)
            with self.assertRaisesRegex(ValueError, 'bg_local_response'):
                bg_anchor.initialize_response(model, args)

    def test_training_from_scratch_cues_update_and_mean_is_preserved(self):
        objective = Objective(0, edge_weight=0, ssim_weight=0)
        args = SimpleNamespace(coarse_loss_weight=.1, fine_gradient_weight=.05,
                               region_mean_weight=.1, preclamp_i_weight=0.)
        for group in GROUPS:
            model = bg_anchor.AnchorCIDNet(group)
            optimizer = torch.optim.Adam(model.parameters(), lr=1.e-4)
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                loss = bg_local.backward(model, self.x, scene_cdf(self.x), self.x * 5, objective, args)
                self.assertTrue(torch.isfinite(loss))
                torch.nn.utils.clip_grad_norm_(model.parameters(), .01, error_if_nonfinite=True)
                optimizer.step()
            report = bg_anchor.after_epoch(model, args, 1)
            for key in ('rank_stem_norm', 'rank_guide_norm', 'color_guide_norm'):
                self.assertGreater(report[key], 0, (group, key))
            self.assertIsNone(model.epoch_stats)
            model.eval()
            with torch.no_grad():
                est = model.estimate(*model.input_features(self.x))
            torch.testing.assert_close(F.avg_pool2d(est.state[:, 2:], 2),
                                       F.avg_pool2d(est.prior.clamp_min(bg_local.FLOOR), 2))


if __name__ == '__main__':
    unittest.main()
