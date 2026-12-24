import argparse
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments import bg_local_response_memory as memory
from experiments import bg_local_response_online as online
from experiments import build_response_bank as builder
from experiments import response_bank as bank
from experiments.memory_retrieval import BETAS, descriptor


def student(mode):
    parser = argparse.ArgumentParser()
    online.options(parser)
    args = parser.parse_args(['--memory-mode', mode, '--online-warmup', '1',
                              '--online-refresh', '2', '--online-ramp', '2'])
    args.eval_protocol = 'plain'
    args.alpha = 1.
    model = online.OnlineResponseCIDNet()
    memory.configure(model, vars(args))
    model.train_pairs = None
    model.train_groups = torch.tensor([0, 1, 2])
    model.train_hashes = [('a', 'b'), ('c', 'd'), ('e', 'f')]
    return model, args


def records(model, rgb, score=1., local=False):
    data = dict(format=bank.FORMAT, betas=BETAS, hashes=model.train_hashes, groups=model.train_groups,
                keys=descriptor(bank.thumbnail(rgb)).expand(3, -1).clone(),
                scores=torch.tensor([[0., 0., score]] * 3))
    if local:
        data.update(encoder=bank.KeyEncoder(model).state_dict(),
                    local_keys=torch.randn(3, 3, 150, 144).half(), gains=torch.randn(3, 3, 150))
    return data


class OnlineResponseTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.rgb = torch.rand(1, 3, 32, 32) * .4

    def test_warmup_matches_plain_response_and_ramps(self):
        model, args = student('global')
        with patch.object(online, 'collect', return_value=records(model, self.rgb)) as probe:
            online.before_epoch(model, args, 1)
            probe.assert_not_called()
            beta, scale = model.condition(self.rgb)
            self.assertIsNone(scale)
            reference = model.beta(memory.aa.thumbnail(self.rgb))
            torch.testing.assert_close(beta, reference, rtol=0, atol=0)
            online.before_epoch(model, args, 2)
            half, _ = model.condition(self.rgb, ids=torch.tensor([0]))
            online.before_epoch(model, args, 3)
            full, _ = model.condition(self.rgb, ids=torch.tensor([0]))
            self.assertGreater(full.item(), half.item())
            torch.testing.assert_close(half, (reference + full) / 2)
            self.assertEqual(probe.call_count, 1)
            self.assertFalse(probe.call_args.kwargs['local'])

    def test_refresh_or_freeze_with_matching_start(self):
        for interval in (0, 2):
            model, args = student('global')
            args.online_refresh = interval
            measured = [records(model, self.rgb, x) for x in (1., 3.)]
            with patch.object(online, 'collect', side_effect=measured) as probe:
                for epoch in range(1, 6):
                    online.before_epoch(model, args, epoch)
            self.assertEqual(probe.call_count, 2 if interval else 1)
            self.assertEqual(model.last_refresh, 4 if interval else 2)
            self.assertEqual(model.bank.scores[0, 2].item(), 2.5 if interval else 1.)

    def test_checkpoint_restores_joint_without_teacher_or_train_set(self):
        model, args = student('joint')
        with patch.object(online, 'collect', return_value=records(model, self.rgb, local=True)):
            online.before_epoch(model, args, 2)
        model.eval()
        with torch.no_grad():
            model.local_strength.fill_(.1)
            expected = model(self.rgb)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = online.OnlineResponseCIDNet()
        restored.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True))
        memory.configure(restored, vars(args))
        restored.eval()
        self.assertEqual(restored.last_refresh, 2)
        self.assertEqual(restored.memory_strength, .5)
        self.assertFalse(list(restored.bank.parameters()))
        self.assertFalse(hasattr(restored, 'train_pairs'))
        with torch.no_grad():
            torch.testing.assert_close(restored(self.rgb), expected, rtol=0, atol=0)
        with patch.object(online, 'collect') as probe:
            online.before_epoch(restored, args, 3)
            probe.assert_not_called()

    def test_refresh_replaces_keys_but_smooths_aligned_gains(self):
        model, _ = student('joint')
        old = records(model, self.rgb, local=True)
        new = records(model, self.rgb, local=True)
        original_keys = new['local_keys'].clone()
        expected = .75 * new['gains'] + .25 * old['gains']
        online.blend_history(new, old, .25)
        torch.testing.assert_close(new['gains'], expected)
        torch.testing.assert_close(new['local_keys'], original_keys)
        new['groups'] = torch.tensor([0, 1, 0])
        with self.assertRaisesRegex(ValueError, 'different training pairs'):
            online.blend_history(new, old, .25)

    def test_real_refresh_bypasses_retrieval_and_restores_training(self):
        model, _ = student('global')
        model.train()
        flags = model.trans.gated, model.trans.gated2, model.trans.alpha
        pairs = [(self.rgb[0], self.rgb[0] * 2), (self.rgb[0] / 2, self.rgb[0])]
        with patch.object(model, 'condition', side_effect=AssertionError('recursive retrieval')):
            data = builder.collect(model, pairs, model.train_hashes[:2], model.train_groups[:2],
                                   'lolv2-real', 1., local=False)
        self.assertEqual(tuple(data['scores'].shape), (2, 3))
        self.assertNotIn('encoder', data)
        self.assertTrue(model.training)
        self.assertTrue(model.beta_out.weight.requires_grad)
        self.assertEqual(flags, (model.trans.gated, model.trans.gated2, model.trans.alpha))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_off_skips_build_and_reject_external_warm_start(self):
        model, args = student('off')
        with patch.object(online, 'collect') as probe:
            online.before_epoch(model, args, 50)
            probe.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'scratch'):
            online.setup_run(model, SimpleNamespace(init='teacher.pt'), {}, None)
