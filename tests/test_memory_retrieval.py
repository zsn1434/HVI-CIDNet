import unittest

import torch

from experiments.memory_retrieval import GRID, THUMB, descriptor, global_query, local_keys, local_vote, patches


class KeyTest(unittest.TestCase):
    def test_overlapping_windows_use_valid_edges_and_row_major_order(self):
        ramp = torch.arange(600.).reshape(1, 1, 20, 30)
        pooled = patches(ramp).flatten()
        self.assertEqual(pooled.numel(), 150)
        for i, j in ((0, 0), (1, 2), (9, 14)):
            block = ramp[..., max(0, i*2 - 1):i*2 + 3, max(0, j*2 - 1):j*2 + 3]
            self.assertEqual(pooled[i * GRID[1] + j], block.mean())

    def test_dark_and_grayscale_descriptors(self):
        x = torch.zeros(2, 3, *THUMB)
        x[1].fill_(.5)
        keys = descriptor(x.half().requires_grad_())
        self.assertEqual(tuple(keys.shape), (2, 52))
        self.assertFalse(keys.requires_grad)
        self.assertTrue(keys.isfinite().all())
        torch.testing.assert_close(keys[:, 14], torch.zeros(2))  # response = 0 at gray and black
        torch.testing.assert_close(keys[0, 15], torch.tensor(1.e-6).log())
        torch.testing.assert_close(keys[1, :4], torch.full((4,), .5 * 255.).log1p())

    def test_local_keys_normalize_streams_before_pooling(self):
        a = torch.ones(2, 72, 40, 60, requires_grad=True)
        key = local_keys(a, -a * 3.)
        self.assertEqual(tuple(key.shape), (2, 150, 144))
        self.assertFalse(key.requires_grad)
        torch.testing.assert_close(key[:, :, :72], -key[:, :, 72:])
        torch.testing.assert_close(key.norm(dim=-1), torch.full((2, 150), 2 ** .5))


class GlobalQueryTest(unittest.TestCase):
    def test_masking_is_equivalent_to_removing_references(self):
        bank = torch.tensor([[-20.], [2.], [3.], [50.]])
        scores = torch.tensor([[100., 0., 0.], [5., 6., 7.], [5., 7., 8.], [0., 0., 99.]])
        q = torch.tensor([[2.1], [3.7]], requires_grad=True)
        mask = torch.tensor([[True, False, False, True], [False, True, False, False]])
        batch = global_query(q, q, bank, scores, mask, 8, .2)
        self.assertFalse(batch.beta.requires_grad)
        self.assertEqual(tuple(batch.beta.shape), (2, 1, 1, 1))
        self.assertEqual(batch.valid.sum(1).tolist(), [2, 3])
        self.assertFalse((mask.gather(1, batch.index) & batch.valid).any())
        for i in (0, 1):
            a = q[i:i+1]
            expected = global_query(a, a, bank[~mask[i]], scores[~mask[i]], None, 8, .2)
            torch.testing.assert_close(batch.beta[i], expected.beta[0])
            torch.testing.assert_close(batch.confidence[i], expected.confidence[0])

    def test_empty_or_flat_evidence_falls_back(self):
        bank = torch.zeros(3, 2)
        scores = torch.tensor([[12., 12., 12.], [4., 4., 4.], [8., 8., 8.]])
        mask = torch.tensor([[True]*3, [False]*3])
        result = global_query(bank[:2], bank[:2], bank, scores, mask, 2, .2)
        self.assertEqual(result.valid.sum(1).tolist(), [0, 2])
        self.assertEqual(result.beta.flatten().tolist(), [.5, .5])
        self.assertEqual(result.confidence.flatten().tolist(), [0., 0.])

    def test_intermediate_beta_and_reduced_confidence_on_unstable_or_far_query(self):
        bank = torch.tensor([[0.], [.1], [.9], [1.]])
        scores = torch.tensor([[4., 4., 4.5]] * 2 + [[4.5, 4., 4.]] * 2)
        q = torch.tensor([[.05], [.05], [-100.]])
        alt = torch.tensor([[.05], [1.], [-100.]])
        result = global_query(q, alt, bank, scores, None, 2, .25)
        expected = (scores[0] / .25).softmax(0) @ torch.tensor([0., .5, 1.])
        torch.testing.assert_close(result.beta.flatten(), expected.expand(3))
        stable, unstable, far = result.confidence.flatten()
        self.assertGreater(stable, unstable)
        self.assertGreater(stable, far)


class LocalVoteTest(unittest.TestCase):
    def test_zero_features_do_not_select_arbitrary_first_region(self):
        query = torch.ones(2, 150, 2)
        query[0].zero_()
        bank = torch.ones(2, 3, 150, 2)
        bank[1].zero_()
        result = local_vote(query, torch.zeros(2), torch.arange(2)[:, None],
                            torch.ones(2, 1, dtype=torch.bool), bank, torch.ones(2, 3, 150))
        torch.testing.assert_close(result, torch.zeros_like(result))

    def test_match_each_anchor_before_interpolation_and_honor_valid_mask(self):
        query = torch.tensor([1., 0.]).expand(3, 150, 2)
        bank = torch.zeros(2, 3, 150, 2).half()
        bank[..., 1] = 2.
        gains = torch.zeros(2, 3, 150).half()
        for b, gain in enumerate((2., -1., -3.)):
            bank[0, b, 10+b] = torch.tensor([2., 0.])
            gains[0, b, 10+b] = gain
        gains[1].fill_(100.)
        beta = torch.tensor([.25, .75, 1.], requires_grad=True).view(3, 1, 1, 1)
        index = torch.tensor([[0, 1]]*3)
        valid = torch.tensor([[True, False], [True, False], [False, False]])
        actual = local_vote(query, beta, index, valid, bank, gains)
        self.assertFalse(actual.requires_grad)
        self.assertEqual(tuple(actual.shape), (3, 1, *GRID))
        expected = torch.tensor([.5/.501, -2./2.001, 0.])[:, None, None, None]
        torch.testing.assert_close(actual, expected.expand_as(actual))

    def test_conflicting_votes_cancel_across_chunks(self):
        query = torch.ones(2, 150, 1)
        bank = torch.ones(34, 3, 150, 1)
        gain = torch.ones(34, 3, 150)
        gain[17:].neg_()
        index = torch.arange(34).repeat(2, 1)
        valid = torch.ones_like(index, dtype=torch.bool)
        result = local_vote(query, torch.tensor([0., 1.]), index, valid, bank, gain)
        torch.testing.assert_close(result, torch.zeros_like(result))
