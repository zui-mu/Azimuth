"""Check the matched sampler and deterministic stand-in inference."""
import unittest

import torch

from run_diagnostics import cached_inference, step_batches


class MatchedScheduleTests(unittest.TestCase):
    def test_same_seed_always_gives_aligned_pairs_and_appearances(self):
        def first(seed):
            return list(step_batches(24, 8, seed, 4))
        one = first(343701)
        two = first(343701)
        other = first(343702)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(one, two)))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(one, other)))
        for batch in one:
            self.assertEqual(batch.shape, (6,))
            self.assertTrue(torch.equal(batch[:3] + 1, batch[3:]))
            self.assertTrue((batch[:2] < 16).all() and batch[2] >= 16)

    def test_cached_inference_rejects_an_unseen_input(self):
        tokens = torch.arange(12).reshape(2, 3, 2)
        values = torch.ones(2, 69)
        emit = cached_inference(tokens, values)
        torch.testing.assert_close(emit(tokens), values)
        with self.assertRaises(ValueError):
            emit(tokens.flip(0))


if __name__ == "__main__":
    unittest.main()
