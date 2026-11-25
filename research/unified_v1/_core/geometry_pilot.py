"""Frozen inference subset of geometry_pilot.py."""

from .pose_net import unpack_pose

def parameters(raw, checkpoint):
    return unpack_pose(raw * checkpoint['target_scale'] + checkpoint['target_mean'], checkpoint['fixed_pose'])
