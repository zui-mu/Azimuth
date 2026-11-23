import unittest
from collections import Counter
from itertools import combinations

import torch

from triplet_views import NARROW, ORIGINAL, TRAIN_TRIPLETS, WIDE, triplet_schedule


class TripletScheduleTests(unittest.TestCase):
    def test_training_set_reserves_both_probe_triplets(self):
        possible = set(combinations(range(6), 3))
        self.assertIn(ORIGINAL, TRAIN_TRIPLETS)
        self.assertEqual(set(TRAIN_TRIPLETS), possible - {NARROW, WIDE})
        self.assertEqual(len(TRAIN_TRIPLETS), 18)

    def test_240_steps_balance_all_training_triplets(self):
        schedule = triplet_schedule(343701, 240)
        self.assertEqual(len(schedule), 240)
        self.assertEqual(sorted(Counter(schedule).values()), [13] * 12 + [14] * 6)
        for start in range(0, 240 - 17, 18):
            self.assertEqual(set(schedule[start:start + 18]), set(TRAIN_TRIPLETS))

    def test_private_rng_and_seeded_prefix(self):
        rng = torch.random.get_rng_state()
        first = triplet_schedule(343701, 240)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(first[:5], triplet_schedule(343701, 5))
        self.assertNotEqual(first, triplet_schedule(343702, 240))
        self.assertEqual(triplet_schedule(343701, 0), ())
        with self.assertRaises(ValueError):
            triplet_schedule(343701, -1)


if __name__ == "__main__":
    unittest.main()
