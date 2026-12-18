"""Upper locator and stage4 checkpoint loading with original identity checks."""

import torch

from azimuth.perception.arm_pose import ArmPoseFusion
from azimuth.perception.images import IMAGE_SIZE
from azimuth.perception.upper_body_net import JOINT_NAMES, UpperBodyNet


ARM_JOINT_NAMES = JOINT_NAMES


def load_locator(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['joint_names'] != list(ARM_JOINT_NAMES) or tuple(checkpoint['image_size']) != IMAGE_SIZE:
        raise ValueError('Locator checkpoint does not match arm joints or input shape')
    locator = UpperBodyNet().to(device).eval()
    locator.load_state_dict(checkpoint['model_state'])
    locator.requires_grad_(False)
    return locator


def load_pose_weights(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    model = ArmPoseFusion(checkpoint['arm_mean']).to(device).eval()
    model.load_state_dict(checkpoint['model_state'])
    return model, checkpoint
