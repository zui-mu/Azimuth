"""Lower-body locator and encode_lower perception runtime."""

import torch
from torch import nn
from torch.nn import functional as F

from azimuth.perception.images import normalize
from azimuth.perception.upper_body_net import UpperBodyNet, decode_pixels


POINTS = 10


def lower_locator(upper=None):
    model = UpperBodyNet()
    if upper is not None:
        model.load_state_dict(upper.state_dict())
    model.visibility = nn.Linear(64, POINTS)
    model.location[-1] = nn.Conv2d(32, POINTS, 1)
    return model


@torch.no_grad()
def encode_lower(pictures, camera, lower_encoder_path):
    locator = lower_locator().eval().requires_grad_(False)
    locator.load_state_dict(torch.load(lower_encoder_path, weights_only=True, map_location='cpu')['lower'])
    spatial = []
    tokens = []
    hook = locator.location.register_forward_pre_hook(lambda _, x: spatial.append(x[0][:, :24]))
    try:
        for batch in pictures.split(24):
            heatmaps, confidence = locator(normalize(batch))
            visual = F.adaptive_avg_pool2d(spatial.pop(), (6, 8)).flatten(1)
            tokens.append(torch.cat((visual, decode_pixels(heatmaps).flatten(1) * 2 - 1, confidence.sigmoid()), 1))
    finally:
        hook.remove()
    return torch.cat((torch.cat(tokens), camera), 1)
