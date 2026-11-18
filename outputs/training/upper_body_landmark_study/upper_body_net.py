"""Locate six upper-body SMPL-X joints from one RGB image."""

import torch
from torch import nn
from torch.nn import functional as F


JOINT_NAMES = ('left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
               'left_wrist', 'right_wrist')


def _conv(in_channels, out_channels, *, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride,
                                  padding=dilation, dilation=dilation, bias=False),
                         nn.GroupNorm(8, out_channels), nn.SiLU())


class UpperBodyNet(nn.Module):
    """Compact encoder and spatial decoder with a whole-image context vector."""

    def __init__(self):
        super().__init__()
        self.stem = _conv(3, 16, stride=2)
        self.fine = _conv(16, 24, stride=2)
        self.middle = _conv(24, 40, stride=2)
        self.coarse = nn.Sequential(_conv(40, 64, stride=2), _conv(64, 64, dilation=2))
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(64 * 12, 64), nn.SiLU(),
        )
        self.context_channels = nn.Linear(64, 24)
        self.visibility = nn.Linear(64, len(JOINT_NAMES))
        self.coarse_projection = nn.Conv2d(64, 32, 1)
        self.middle_projection = nn.Conv2d(40, 32, 1)
        self.middle_fusion = _conv(32, 24)
        self.location = nn.Sequential(_conv(24 + 2, 32), nn.Conv2d(32, len(JOINT_NAMES), 1))

    def forward(self, images):
        fine = self.fine(self.stem(images))
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        global_context = self.global_context(coarse)

        projected = F.interpolate(self.coarse_projection(coarse), size=middle.shape[-2:],
                                  mode='bilinear', align_corners=False)
        middle = self.middle_fusion(self.middle_projection(middle) + projected)
        spatial = fine + F.interpolate(middle, size=fine.shape[-2:], mode='bilinear', align_corners=False)
        spatial = spatial + self.context_channels(global_context)[..., None, None]
        # Image positions help identify mirrored configurations in a shared convolutional head.
        x, y = _pixel_centres(spatial)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        coordinates = torch.stack((grid_x, grid_y)).mul(2).sub(1)
        coordinates = coordinates.unsqueeze(0).expand(images.shape[0], -1, -1, -1)
        return self.location(torch.cat((spatial, coordinates), dim=1)), self.visibility(global_context)


def _pixel_centres(feature_map):
    height, width = feature_map.shape[-2:]
    options = {'dtype': feature_map.dtype, 'device': feature_map.device}
    return ((torch.arange(width, **options) + .5) / width,
            (torch.arange(height, **options) + .5) / height)


def expectation_pixels(logits):
    """Differentiable global expectation in normalized image XY coordinates."""
    x, y = _pixel_centres(logits)
    probabilities = logits.flatten(-2).softmax(-1).reshape_as(logits)
    mean_x = (probabilities.sum(-2) * x).sum(-1)
    mean_y = (probabilities.sum(-1) * y).sum(-1)
    return torch.stack((mean_x, mean_y), dim=-1)


def decode_pixels(logits):
    """Refine each heatmap maximum within a 5×5 window in normalized XY."""
    height, width = logits.shape[-2:]
    peak = logits.flatten(-2).argmax(-1)
    peak_x = peak.remainder(width)[..., None]
    peak_y = peak.div(width, rounding_mode='floor')[..., None]
    near_x = (torch.arange(width, device=logits.device) - peak_x).abs() <= 2
    near_y = (torch.arange(height, device=logits.device) - peak_y).abs() <= 2
    nearby = near_y.unsqueeze(-1) & near_x.unsqueeze(-2)
    return expectation_pixels(logits.masked_fill(~nearby, -torch.inf))
