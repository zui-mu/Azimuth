"""Multi-view RGB initialization for the neutral SMPL-X body."""
import torch
from torch import nn

from ..body import axis_angle_to_matrix


POSE_JOINTS = 22
CAMERA_FEATURES = 16
OUTPUT_DIM = POSE_JOINTS * 3 + 3


class MultiViewPose(nn.Module):
    """Encode paired image and camera features, then pool over input views."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(20, 28, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((6, 8)), nn.Flatten(),
            nn.Linear(28 * 6 * 8, 96), nn.LayerNorm(96), nn.GELU(),
        )
        self.view = nn.Sequential(nn.Linear(96 + CAMERA_FEATURES, 96), nn.GELU())
        self.regressor = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, OUTPUT_DIM))

    def forward(self, images, cameras):
        batch, views = images.shape[:2]
        features = self.encoder(images.flatten(0, 1)).reshape(batch, views, -1)
        fused = self.view(torch.cat((features, cameras), dim=-1)).mean(dim=1)
        return self.regressor(fused)


def pack_pose(pose, transl):
    return torch.cat((pose[..., :POSE_JOINTS, :].flatten(-2), transl), dim=-1)


def unpack_pose(output, fixed_pose):
    active = output[..., :-3].reshape(*output.shape[:-1], POSE_JOINTS, 3)
    fixed = fixed_pose[POSE_JOINTS:].expand(*output.shape[:-1], -1, -1)
    return torch.cat((active, fixed), dim=-2), output[..., -3:]


def fk_joints(pose, transl, rest, offsets, parents, to_chair):
    """Batched SMPL-X joint FK, matching BodyModel's neutral-shape forward pass."""
    local = axis_angle_to_matrix(pose)
    rotation = [local[..., 0, :, :]]
    positions = [rest[0].expand_as(transl)]
    for index, parent in enumerate(parents, 1):
        parent_rotation = rotation[parent]
        rotation.append(parent_rotation @ local[..., index, :, :])
        positions.append(positions[parent] + (parent_rotation @ offsets[index - 1]))
    return (torch.stack(positions, dim=-2) + transl[..., None, :]) @ to_chair.T

