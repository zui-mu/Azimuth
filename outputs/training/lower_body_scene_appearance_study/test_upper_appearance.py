"""Checks for the matched appearance training schedule."""

import unittest

import torch

from train_upper_appearance import paired_styles


class StyleScheduleTests(unittest.TestCase):
    def test_equal_exposure_and_seed(self):
        first = paired_styles(8, torch.Generator().manual_seed(42))
        second = paired_styles(8, torch.Generator().manual_seed(42))
        torch.testing.assert_close(first, second)
        self.assertEqual(torch.bincount(first).tolist(), [4, 4])


if __name__ == '__main__':
    unittest.main()
