import unittest

import torch

from appearance_study import augment_colors, choose_images


class AppearanceStudyTests(unittest.TestCase):
    def test_even_style_sample_keeps_same_image_positions(self):
        first = torch.arange(4)[:, None, None, None].expand(4, 3, 2, 2)
        second = first + 10
        selected = choose_images(first, second, torch.tensor([True, False, False, True]))
        self.assertEqual(selected[:, 0, 0, 0].tolist(), [10, 1, 2, 13])

    def test_augmentation_is_seeded_and_keeps_coordinates(self):
        original = torch.zeros(2, 3, 8, 8, dtype=torch.uint8)
        original[:, :, 4, 5] = 192
        a = augment_colors(original, torch.Generator().manual_seed(9))
        b = augment_colors(original, torch.Generator().manual_seed(9))
        torch.testing.assert_close(a, b)
        self.assertEqual(tuple(a.shape), tuple(original.shape))
        self.assertTrue(torch.all(a.flatten(-2).argmax(-1) == 4 * 8 + 5))


if __name__ == '__main__':
    unittest.main()
