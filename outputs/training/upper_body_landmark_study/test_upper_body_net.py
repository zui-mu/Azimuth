import unittest

import torch

try:
    from azimuth.training.upper_body_net import UpperBodyNet, decode_pixels, expectation_pixels
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.upper_body_net':
        raise
    from upper_body_net import UpperBodyNet, decode_pixels, expectation_pixels


class UpperBodyNetTests(unittest.TestCase):
    def test_single_view_network_preserves_spatial_outputs(self):
        torch.set_num_threads(2)
        network = UpperBodyNet()
        logits, visibility = network(torch.randn(2, 3, 144, 192))
        self.assertEqual(logits.shape, (2, 6, 36, 48))
        self.assertEqual(visibility.shape, (2, 6))
        (logits.square().mean() + visibility.square().mean()).backward()
        self.assertTrue(any(parameter.grad.abs().max() > 0 for parameter in network.parameters()))

    def test_decoder_uses_normalized_xy_at_heatmap_bin_centres(self):
        logits = torch.full((1, 1, 7, 11), -100.)
        logits[0, 0, 0, 10] = 0.
        expected = torch.tensor([[[10.5 / 11, .5 / 7]]])
        torch.testing.assert_close(decode_pixels(logits), expected)

    def test_local_peak_decoder_does_not_average_separate_modes(self):
        logits = torch.full((1, 1, 8, 12), -100.)
        logits[0, 0, 1, 2] = 0.
        logits[0, 0, 1, 3] = torch.tensor(.25).log()
        logits[0, 0, 6, 10] = -.01
        expected = torch.tensor([[[2.7 / 12, 1.5 / 8]]])
        torch.testing.assert_close(decode_pixels(logits), expected)
        self.assertGreater(expectation_pixels(logits)[0, 0, 0].item(), .4)

    def test_global_expectation_backpropagates_to_heatmap(self):
        logits = torch.zeros(1, 6, 7, 9, requires_grad=True)
        pixels = expectation_pixels(logits)
        torch.testing.assert_close(pixels, torch.full((1, 6, 2), .5))
        pixels[..., 0].sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().max().item(), 0.)


if __name__ == '__main__':
    unittest.main()
