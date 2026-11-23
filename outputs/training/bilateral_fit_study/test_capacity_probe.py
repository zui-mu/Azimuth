import unittest

import torch

from capacity_probe import minimum_norm_affine


class AffineProbeTests(unittest.TestCase):
    def test_matches_exact_targets_with_augmented_bias(self):
        x = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
        y = torch.tensor([[4., 3.], [1., -3.], [.5, 1.]])
        delta, spectrum, rank = minimum_norm_affine(x, y)
        augmented = torch.cat((x.double(), torch.ones(3, 1, dtype=torch.double)), dim=1)
        self.assertEqual(rank, 3)
        self.assertEqual(len(spectrum), 3)
        torch.testing.assert_close(augmented @ delta, y.double(), atol=1e-12, rtol=1e-12)

    def test_rank_deficiency_with_identical_features_returns_the_least_squares_mean(self):
        x = torch.ones(2, 2)
        y = torch.tensor([[2.], [4.]])
        delta, _, rank = minimum_norm_affine(x, y)
        self.assertEqual(rank, 1)
        torch.testing.assert_close(delta, torch.ones(3, 1, dtype=torch.double))

    def test_refuses_mismatched_row_count(self):
        with self.assertRaises(ValueError):
            minimum_norm_affine(torch.zeros(2, 3), torch.ones(1, 2))


if __name__ == "__main__":
    unittest.main()
