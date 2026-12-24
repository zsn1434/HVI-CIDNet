import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from experiments import aa, bg_local_response as response
from experiments import bg_local_response_memory as memory
from experiments.build_response_bank import predict
from experiments.memory_retrieval import BETAS, descriptor, local_keys
from experiments.response_bank import (FORMAT, ExperienceBank, KeyEncoder, fingerprints,
                                       load_bank, scene_groups, thumbnail)


def model(mode):
    parser = argparse.ArgumentParser()
    memory.options(parser)
    args = parser.parse_args(['--memory-mode', mode])
    net = memory.MemoryResponseCIDNet()
    memory.configure(net, vars(args))
    return net


def fixture(net, low, local=False):
    x = thumbnail(low)
    data = dict(format=FORMAT, betas=BETAS, keys=descriptor(x).expand(3, -1).clone(),
                scores=torch.tensor([[21., 21., 21.6]] * 3), groups=torch.tensor([0, 0, 1]),
                hashes=[(str(i), str(i + 10)) for i in range(3)])
    if local:
        encoder = KeyEncoder(net)
        keys = encoder(x, x.new_zeros(1, 1, 1, 1))
        data.update(encoder=encoder.state_dict(),
                    local_keys=keys[:, None].expand(3, 3, 150, -1).half(),
                    gains=torch.linspace(-1, 1, 150).expand(3, 3, -1))
    return data


class ResponseMemoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.low = .3 * torch.rand(1, 3, 32, 48)

    def test_off_is_original_and_global_disables_all_local_processing(self):
        net = model('off').eval()
        ref = response.ResponseLocalCIDNet().eval()
        net.load_state_dict(ref.state_dict(), strict=False)
        with torch.no_grad():
            expected = ref(self.low)
            torch.testing.assert_close(net(self.low), expected, rtol=0, atol=0)
            beta = ref.beta(aa.thumbnail(self.low))
            torch.testing.assert_close(predict(ref, self.low, beta, 1.), expected, rtol=0, atol=0)
            net.memory_mode = 'global'
            net.bank = ExperienceBank(net, fixture(net, self.low), local=False)
            self.assertFalse(hasattr(net.bank, 'encoder'))
            net.gain.fill_(1.)
            net.local_strength.fill_(1.)
            net.memory_mix = 0.
            torch.testing.assert_close(net(self.low), expected, rtol=0, atol=0)
            net.memory_mix = .5
            fused, scale = net.condition(self.low)
            self.assertIsNone(scale)
            lookup = net.bank.retrieve(thumbnail(self.low), None, 8, .2)
            self.assertGreater(fused.item(), beta.item())
            torch.testing.assert_close(fused, torch.lerp(beta, lookup.beta, .5 * lookup.confidence))
            torch.testing.assert_close(net(self.low), ref.forward_with_beta(self.low, fused))

    def test_matching_prefix_and_frozen_bank(self):
        net = model('joint')
        data = fixture(net, self.low, local=True)
        net.bank = ExperienceBank(net, data, local=True)
        net.train()
        self.assertFalse(net.bank.encoder.training)
        self.assertFalse(any(k.startswith('bank.') for k in net.state_dict()))
        self.assertFalse(list(net.bank.parameters()))
        beta = torch.full((1, 1, 1, 1), .35)
        hvi = net.encode_color(self.low, beta)
        _, hv, light = net.half_encoder(hvi, net.IE_block0(hvi[:, 2:]))
        expected = local_keys(net.HVE_block2(hv), net.IE_block2(light))
        with torch.no_grad():
            next(net.HVE_block2.parameters()).zero_()
        torch.testing.assert_close(net.bank.encoder(self.low, beta), expected)

    def test_scene_exclusion_and_gradients(self):
        net = model('joint')
        net.bank = ExperienceBank(net, fixture(net, self.low, local=True), local=True)
        with self.assertRaisesRegex(ValueError, 'indices'):
            net.condition(self.low)
        ids = torch.tensor([0])
        neighbors = net.bank.retrieve(thumbnail(self.low), ids, 8, .2)
        self.assertEqual(neighbors.index[neighbors.valid].tolist(), [2])
        beta, scale = net.condition(self.low, ids=ids)
        torch.testing.assert_close(scale, torch.ones_like(scale))
        (beta.sum() + (scale * torch.randn_like(scale)).sum()).backward()
        for p in (net.beta_out.bias, net.local_strength, net.gain):
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.abs().sum(), 0.)
        with torch.no_grad():
            net.local_strength.fill_(.05)
            net.gain.fill_(.1)
        _, scale = net.condition(self.low, ids=ids)
        self.assertGreater(scale.std(), 0.)
        torch.testing.assert_close(scale.mean(), torch.tensor(1.1))

    def test_crop_alignment_and_centering(self):
        votes = torch.arange(150.).reshape(1, 1, 10, 15)
        box = torch.tensor([[.2, .1, .6, .6]])
        aligned = memory.aligned_vote(votes, box, (5, 6))
        region = votes[:, :, 1:6, 3:9]
        torch.testing.assert_close(aligned, region - region.mean(), atol=1.e-5, rtol=0.)

    def test_duplicate_and_manual_scene_grouping(self):
        pairs = [(Path(f'low{i}.png'), None) for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / 'scenes.csv'
            csv.write_text('low,scene\nlow0.png,A\nlow1.png,A\nlow2.png,B\nlow3.png,C\n')
            groups = scene_groups(pairs, [('a', 'b'), ('c', 'd'), ('e', 'd'), ('f', 'g')], csv)
            self.assertEqual(len(groups.unique()), 2)
            self.assertEqual(groups[0], groups[2])
            self.assertNotEqual(groups[0], groups[3])

    def test_bank_integrity_and_split_guard(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bank.pt'
            data = fixture(model('global'), self.low)
            paths = [Path(d) / f'{i}.png' for i in range(6)]
            for i, p in enumerate(paths):
                Image.new('RGB', (16, 16), (0, i, 0)).save(p)
            train = SimpleNamespace(pairs=list(zip(paths[::2], paths[1::2])))
            data['hashes'] = fingerprints(train.pairs)
            torch.save(data, path)
            _, digest = load_bank(path, local=False, train=train)
            self.assertEqual(len(digest), 64)
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                load_bank(path, local=False, expected_hash='wrong')
            with self.assertRaisesRegex(ValueError, 'full bank'):
                load_bank(path, local=True)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                load_bank(path, local=False, validation=train)
            train.pairs.reverse()
            with self.assertRaisesRegex(ValueError, 'ordering'):
                load_bank(path, local=False, train=train)
