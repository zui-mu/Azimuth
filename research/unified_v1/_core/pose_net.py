"""Frozen inference subset of pose_net.py."""

import torch

POSE_JOINTS = 22

CAMERA_FEATURES = 16

OUTPUT_DIM = POSE_JOINTS * 3 + 3

def pack_pose(pose, transl):
    return torch.cat((pose[..., :POSE_JOINTS, :].flatten(-2), transl), dim=-1)

def unpack_pose(output, fixed_pose):
    active = output[..., :-3].reshape(*output.shape[:-1], POSE_JOINTS, 3)
    fixed = fixed_pose[POSE_JOINTS:].expand(*output.shape[:-1], -1, -1)
    return (torch.cat((active, fixed), dim=-2), output[..., -3:])
