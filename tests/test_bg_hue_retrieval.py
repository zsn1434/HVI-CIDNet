"""Check the three Hue retrieval paths on synthetic CPU inputs."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments.ay import luma
from experiments.bg_hue_retrieval import GROUPS, HueRetrievalCIDNet, after_epoch, backward, record_routes
from experiments.bg_light_cues import LightPrior


def model(group):
    torch.manual_seed(194)
    return HueRetrievalCIDNet(group).eval()


def capture(layers):
    calls = {}
    for name, layer in layers.items():
        def record(_, args, output, key=name):
            calls[key] = (args, output)
        layer.register_forward_hook(record)
    return calls


class HueRetrievalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(817)
        self.rgb = .3 * torch.rand(2, 3, 16, 24)
        self.rgb[:, :, :2] = 0.
        self.rgb[:, :, 2:4] = .1

    @torch.no_grad()
    def test_max_coordinate_and_per_pixel_light_sources(self):
        self.assertEqual(GROUPS, ('retrieve', 'shared', 'decoder'))
        with self.assertRaises(ValueError):
            model('unknown')
        peak = self.rgb.amax(1, keepdim=True)
        floor = self.rgb.amin(1, keepdim=True)
        i2 = luma(self.rgb.square()).sqrt()
        for group in GROUPS:
            with self.subTest(group=group):
                net = model(group)
                self.assertIsInstance(net.prior, LightPrior)
                self.assertEqual(net.prior.kind, 'hue')
                hvi, stem, cue = net.input_features(self.rgb)
                torch.testing.assert_close(hvi, net.trans.HVIT(self.rgb))
                self.assertEqual(cue.hue.shape, (2, 8, 16, 24))
                torch.testing.assert_close(cue.hue, net.prior(self.rgb))
                hue_light = torch.lerp(floor, peak, net.prior.readout(cue.hue).sigmoid())
                torch.testing.assert_close(cue.candidates, torch.cat((peak, hue_light, i2), 1))
                self.assertEqual(cue.weights.shape, self.rgb.shape)
                self.assertTrue((cue.weights > 0).all())
                torch.testing.assert_close(cue.weights.sum(1, keepdim=True), torch.ones_like(peak))
                torch.testing.assert_close(cue.light, (cue.weights * cue.candidates).sum(1, keepdim=True))
                torch.testing.assert_close(cue.light[:, :, :4], peak[:, :, :4])
                torch.testing.assert_close(stem, net.IE_block0(cue.light))
                torch.testing.assert_close(net.enhance(hvi, stem, cue), net(self.rgb))

    @torch.no_grad()
    def test_query_reads_source_tokens_and_the_same_weights_mix_features(self):
        net = model('retrieve')
        read = net.retrieval
        calls = capture({'query': read.query, 'context': read.context, 'keys': read.keys})
        net.feature_residual.weight.normal_(std=.1)
        _, stem, cue = net.input_features(self.rgb)
        (tokens,), local = calls['query']
        (pooled,), context = calls['context']
        (key_tokens,), keys = calls['keys']
        torch.testing.assert_close(tokens, key_tokens)
        torch.testing.assert_close(pooled, tokens.mean((2, 3), keepdim=True))
        query = (local + context).unsqueeze(1)
        scores = F.cosine_similarity(query, keys.unflatten(1, (3, 8)), dim=2)
        torch.testing.assert_close(cue.weights, (scores / .35).softmax(1))
        self.assertTrue((cue.weights.std((2, 3)) > 0).all())
        features = (tokens.unflatten(1, (3, 8)) * cue.weights.unsqueeze(2)).sum(1)
        torch.testing.assert_close(cue.features, features)
        torch.testing.assert_close(stem, net.IE_block0(cue.light) + net.feature_residual(features))

    @torch.no_grad()
    def test_coarse_and_fine_inputs_and_hv_only_detail(self):
        for group in GROUPS:
            with self.subTest(group=group):
                net = model(group)
                hvi, stem, cue = net.input_features(self.rgb)
                # Fixed offsets distinguish draft, coarse and final states at every pixel.
                net.coarse[-1].bias.copy_(torch.tensor([.02, -.01, .01]))
                net.coarse_guide[-1].bias.fill_(.03)
                net.fine[-1].bias.copy_(torch.tensor([-.05, .06]))
                layers = ('HVD_block0', 'ID_block0', 'coarse', 'coarse_guide', 'fine')
                seen = capture({name: getattr(net, name) for name in layers})
                with patch.object(net, 'decode_color', wraps=net.decode_color) as decode:
                    net.enhance(hvi, stem, cue)
                proposal = torch.cat((seen['HVD_block0'][1], seen['ID_block0'][1]), 1)
                draft = hvi + proposal
                coarse = draft + torch.tensor([.02, -.01, .04])[None, :, None, None]
                if group == 'retrieve':
                    inputs = torch.cat((hvi, proposal), 1)
                    fine = torch.cat((hvi, coarse - hvi), 1)
                else:
                    peak = hvi[:, 2:]
                    intensity = draft[:, 2:].clamp(0., 1.)
                    change = (intensity - peak) / (intensity + peak).clamp_min(2. / 255.)
                    inputs = torch.cat((draft, peak, cue.light, change), 1)
                    fine = torch.cat((coarse, cue.hue), 1)
                for name in ('coarse', 'coarse_guide'):
                    torch.testing.assert_close(seen[name][0][0], F.avg_pool2d(inputs, 2))
                torch.testing.assert_close(seen['fine'][0][0], fine)
                final = coarse + torch.tensor([-.05, .06, 0.])[None, :, None, None]
                torch.testing.assert_close(decode.call_args.args[0], final)

    @torch.no_grad()
    def test_decoder_starts_at_shared_then_guides_both_branches(self):
        shared = model('shared')
        net = model('decoder')
        self.assertFalse(hasattr(shared, 'guidance'))
        self.assertEqual(set(net.guidance), {'4', '6'})
        original = shared(self.rgb)
        torch.testing.assert_close(net(self.rgb), original, rtol=0., atol=0.)
        layers = {}
        for level, guide in net.guidance.items():
            for layer in (guide.adjust, guide.condition):
                self.assertFalse(layer.weight.any())
                layer.weight.normal_(std=.1)
            layers[level] = guide
            for branch in ('I_LCA', 'HV_LCA'):
                layers[branch + level] = getattr(net, branch + level)
        calls = capture(dict(layers, ID_block3=net.ID_block3, ID_block1=net.ID_block1))
        hvi, stem, cue = net.input_features(self.rgb)
        self.assertFalse(torch.equal(net.enhance(hvi, stem, cue), original))
        for level, upsample in (('4', 'ID_block3'), ('6', 'ID_block1')):
            (light, hv), updated = calls['I_LCA' + level]
            (guide_input, evidence), (calibrated, message) = calls[level]
            (query, source), _ = calls['HV_LCA' + level]
            self.assertIs(evidence, cue)
            torch.testing.assert_close(guide_input, updated)
            self.assertFalse(torch.equal(calibrated, updated))
            self.assertTrue(message.any())
            torch.testing.assert_close(calls[upsample][0][0], calibrated)
            torch.testing.assert_close(query, hv)
            torch.testing.assert_close(source, light + message)

    def test_rgb_gradients_and_inactive_intensity_lca5(self):
        for group in GROUPS:
            with self.subTest(group=group):
                net = model(group)
                with patch.object(net.I_LCA5, 'forward', side_effect=AssertionError):
                    output = net(self.rgb)
                self.assertEqual(output.shape, self.rgb.shape)
                self.assertTrue(((output >= 0.) & (output <= 1.)).all())
                (output * torch.randn_like(output)).mean().backward()
                for param in net.parameters():
                    if param.grad is not None:
                        self.assertTrue(param.grad.isfinite().all())
                layers = [net.prior.encoder[0], net.prior.readout, net.feature_residual,
                          net.retrieval.query, net.retrieval.context, net.retrieval.keys,
                          net.coarse[-1], net.coarse_guide[-1], net.fine[-1]]
                if group == 'decoder':
                    for guide in net.guidance.values():
                        layers.extend((guide.adjust, guide.condition))
                for layer in layers:
                    self.assertTrue(layer.weight.grad is not None and layer.weight.grad.any(), layer)

    def test_route_statistics_separate_image_and_spatial_variation(self):
        net = model('shared')
        # One image always selects Max. The other alternates between Hue and I2.
        weights = torch.tensor([[[[1., 1.]], [[0., 0.]], [[0., 0.]]],
                                [[[0., 0.]], [[1., 0.]], [[0., 1.]]]])
        for batch in weights.split(1):
            record_routes(net, batch)
        stats = after_epoch(net, None, 1)
        for name, mean, spread in (('max', .5, 0.), ('hue', .25, .25), ('i2', .25, .25)):
            self.assertEqual(stats['w_' + name], mean)
            self.assertEqual(stats['image_std_' + name], mean)
            self.assertEqual(stats['spatial_std_' + name], spread)
        self.assertEqual(stats['route_over_95'], 1.)
        self.assertEqual(after_epoch(net, None, 2), {})

    def test_objective_shares_hue_and_allows_disabling_auxiliary_loss(self):
        target = self.rgb.sqrt()
        for weight in (0., .01):
            net = model('decoder')
            args = SimpleNamespace(prior_weight=weight)
            def objective(model, output, gt):
                return (F.l1_loss(output, gt),)
            with patch.object(net.prior, 'forward', wraps=net.prior.forward) as encode:
                loss = backward(net, self.rgb, target, objective, args)
                encode.assert_called_once_with(self.rgb)
            self.assertTrue(torch.isfinite(loss))
            stats = after_epoch(net, args, 1)
            self.assertEqual('prior_loss' in stats, bool(weight))
            self.assertAlmostEqual(sum(stats['w_' + key] for key in ('max', 'hue', 'i2')), 1., places=6)
            self.assertFalse(net.epoch_stats)


if __name__ == '__main__':
    unittest.main()
