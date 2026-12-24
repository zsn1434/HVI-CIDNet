import argparse
import io
import unittest
from unittest.mock import patch

import torch

from experiments import bg_local_response_all_lca as all_lca
from experiments import bg_local_response_online as online
from experiments import build_response_bank as builder
from experiments import response_bank as bank
from experiments.memory_retrieval import local_vote, patches


def make_student(mode='all-lca'):
    parser = argparse.ArgumentParser()
    all_lca.options(parser)
    args = parser.parse_args(['--memory-mode', mode, '--online-warmup', '1',
                              '--online-ramp', '1', '--online-refresh', '2'])
    args.eval_protocol, args.alpha = 'plain', 1.
    model = all_lca.LCA2CIDNet() if mode == 'lca2' else all_lca.AllLCACIDNet()
    all_lca.configure(model, vars(args))
    return model, args


class AllLCATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(548)
        self.model, self.args = make_student()
        self.rgb = torch.rand(1, 3, 24, 32) * .5
        self.beta = torch.tensor([.5]).view(1, 1, 1, 1)

    @torch.no_grad()
    def test_neutral_path_and_each_separate_intervention_match_base_hooks(self):
        """Use the original forward route and scale only one CAB output as a reference."""
        m = self.model.eval()
        names = all_lca.SITES
        self.assertEqual(set(names), {f'{b}_LCA{i}' for i in range(1, 7) for b in ('I', 'HV')} - {'I_LCA5'})
        identity = {s: 1. for s in names}
        ref = builder.predict(m, self.rgb, self.beta)
        torch.testing.assert_close(builder.predict(m, self.rgb, self.beta, identity), ref, rtol=0, atol=0)
        for name in names:
            with self.subTest(name=name):
                hook = getattr(m, name).ffn.project_out.register_forward_hook(lambda _, inputs, y: y * .9)
                try:
                    expected = builder.predict(m, self.rgb, self.beta)
                finally:
                    hook.remove()
                actual = builder.predict(m, self.rgb, self.beta, {**identity, name: .9})
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertFalse(torch.equal(expected, ref))

    @torch.no_grad()
    def test_batched_labels_match_individual_weak_strong_pairs(self):
        m = self.model.eval()
        m.probe_batch = 5  # odd size deliberately splits a pair
        target = self.rgb * 1.6
        labels = m.measure_sites(self.rgb, target, self.beta, 1.)
        self.assertEqual(tuple(labels.shape), (150, 11))
        self.assertTrue(torch.isfinite(labels).all())
        identity = {s: 1. for s in all_lca.SITES}
        for site in ('I_LCA2', 'HV_LCA4', 'HV_LCA5', 'I_LCA6'):
            error = []
            for factor in (.9, 1.1):
                out = builder.predict(m, self.rgb, self.beta, {**identity, site: factor})
                error.append(patches((out - target).square().mean(1, keepdim=True))[0, :, 0])
            ref = 10 * ((error[0] + 1.e-10) / (error[1] + 1.e-10)).log10()
            torch.testing.assert_close(labels[:, all_lca.SITES.index(site)], ref, rtol=1.e-4, atol=5.e-4)

    @torch.no_grad()
    def test_two_site_probe_matches_columns_of_the_full_bank(self):
        m, _ = make_student('lca2')
        full = self.model.eval()
        m.eval()
        m.load_state_dict({k: v for k, v in full.state_dict().items() if k != 'local_strength'}, strict=False)
        self.assertEqual(m.probe_sites, ('I_LCA2', 'HV_LCA2'))
        target = self.rgb * 1.4
        pair = m.measure_sites(self.rgb, target, self.beta, 1.)
        all_scores = full.measure_sites(self.rgb, target, self.beta, 1.)
        columns = [full.probe_sites.index(s) for s in m.probe_sites]
        self.assertEqual(pair.shape, (150, 2))
        torch.testing.assert_close(pair, all_scores[:, columns], rtol=0, atol=0)
        factors = {'I_LCA2': .93, 'HV_LCA2': 1.08}
        expected = {s: factors.get(s, 1.) for s in full.probe_sites}
        torch.testing.assert_close(builder.predict(m, self.rgb, self.beta, factors),
                                   builder.predict(full, self.rgb, self.beta, expected), rtol=0, atol=0)

    def test_two_site_gradients_and_neutral_start(self):
        m, _ = make_student('lca2')
        m.memory_strength = 1.
        scales = m.local_scales(self.rgb, torch.randn(1, 2, 10, 15), None)
        self.assertEqual(set(scales), {'I_LCA2', 'HV_LCA2'})
        expected = builder.predict(m, self.rgb, self.beta)
        pred = builder.predict(m, self.rgb, self.beta, scales)
        torch.testing.assert_close(pred, expected, rtol=0, atol=0)
        (pred * torch.randn_like(pred)).sum().backward()
        self.assertEqual(m.local_strength.grad.shape, (2,))
        self.assertTrue(m.local_strength.grad.isfinite().all())
        self.assertTrue(m.local_strength.grad.ne(0).all())

    def test_response_start_collects_at_epoch_one_and_refreshes_two_sites(self):
        m, args = make_student('lca2')
        args.online_warmup = 0
        args.command, args.init, args.shuffle_beta = 'train', None, False
        with self.assertRaisesRegex(ValueError, 'scratch'):
            online.setup_run(m, args, vars(args), None)
        m.train_pairs = [(self.rgb[0], self.rgb[0] * 1.5), (self.rgb[0] * .65, self.rgb[0])]
        m.train_hashes = [('a', 'b'), ('c', 'd')]
        m.train_groups = torch.arange(2)
        with patch.object(bank, 'THUMB', (24, 32)):
            online.before_epoch(m, args, 1)
            old = m.entries
            self.assertEqual(m.memory_strength, 1.)
            self.assertEqual(old['sites'], m.probe_sites)
            self.assertEqual(old['gains'].shape, (2, 3, 150, 2))
            online.before_epoch(m, args, 2)
            self.assertIs(m.entries, old)
            with torch.no_grad():
                next(m.HVE_block1.parameters()).add_(.001)
            online.before_epoch(m, args, 3)
            self.assertEqual(m.last_refresh, 3)
            for key in ('scores', 'gains', 'local_keys'):
                self.assertFalse(torch.equal(m.entries[key], old[key]), key)
            restored, _ = make_student('lca2')
            restored.load_state_dict(m.state_dict())
            self.assertEqual(restored.last_refresh, 3)
            torch.testing.assert_close(restored.bank.gains, m.bank.gains)
            with self.assertRaisesRegex(ValueError, 'layout'):
                self.model.install(m.entries)

    def test_location_alignment_ranges_and_gradients(self):
        m = self.model.train()
        m.memory_strength = 1.
        rgb = self.rgb.expand(2, -1, -1, -1)
        vote = torch.rand(2, 11, 10, 15) * 2 - 1
        boxes = torch.tensor([[0., 0., 1., 1.], [.25, .5, 1., .8]])
        scales = m.local_scales(rgb, vote, boxes)
        for name, tensor in scales.items():
            d = all_lca.DOWNSAMPLE[int(name[-1])]
            self.assertEqual(tuple(tensor.shape), (2, 1, 24 // d, 32 // d))
            self.assertTrue((tensor == 1).all())
        pred = builder.predict(m, rgb, self.beta.expand(2, 1, 1, 1), scales)
        (pred * torch.randn_like(pred)).sum().backward()
        self.assertTrue(m.local_strength.grad.isfinite().all())
        self.assertTrue(m.local_strength.grad.ne(0).all())
        self.assertTrue(all(p.grad is None for p in m.I_LCA5.parameters()))
        with torch.no_grad():
            m.local_strength.fill_(10.)
            scales = m.local_scales(rgb, vote, boxes)
            for tensor in scales.values():
                self.assertGreaterEqual(tensor.min().item(), .9)
                self.assertLessEqual(tensor.max().item(), 1.1)
                torch.testing.assert_close(tensor.mean((2, 3)), torch.ones(2, 1))

    def test_shared_match_yields_channelwise_votes(self):
        query = torch.randn(2, 150, 5)
        keys = torch.randn(3, 3, 150, 5)
        gains = torch.randn(3, 3, 150, 11)
        ids = torch.tensor([[0, 1, 2], [1, 0, 2]])
        mask = torch.tensor([[True, True, False], [True, False, False]])
        beta = torch.tensor([.23, .94])
        v = local_vote(query, beta, ids, mask, keys, gains)
        ref = torch.cat([local_vote(query, beta, ids, mask, keys, gains[..., i]) for i in range(11)], dim=1)
        torch.testing.assert_close(v, ref)
        self.assertEqual(tuple(v.shape), (2, 11, 10, 15))

    def test_bank_refresh_and_self_contained_checkpoint(self):
        m, args = self.model, self.args
        m.train_pairs = [(self.rgb[0], self.rgb[0] * 1.5), (self.rgb[0] * .65, self.rgb[0])]
        m.train_hashes = [('a', 'b'), ('c', 'd')]
        m.train_groups = torch.arange(2)
        with patch.object(bank, 'THUMB', (24, 32)):
            online.before_epoch(m, args, 2)
            self.assertEqual(tuple(m.bank.gains.shape), (2, 3, 150, 11))
            self.assertEqual(m.entries['sites'], all_lca.SITES)
            with self.assertRaisesRegex(ValueError, 'layout'):
                m.install({**m.entries, 'sites': tuple(reversed(all_lca.SITES))})
            with torch.no_grad():
                m.local_strength.fill_(.01)
                m.eval()
                expected = m(self.rgb)
                stream = io.BytesIO()
                torch.save(m.state_dict(), stream)
                stream.seek(0)
                restored = all_lca.AllLCACIDNet()
                restored.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True))
                all_lca.configure(restored, vars(args))
                restored.eval()
                torch.testing.assert_close(restored(self.rgb), expected, rtol=0, atol=0)
                self.assertEqual(restored.last_refresh, 2)
                self.assertFalse(list(restored.bank.parameters()))
