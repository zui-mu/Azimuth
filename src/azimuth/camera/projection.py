"""Normalized projection of input-frame joints through calibrated cameras."""

from azimuth.camera.model import project_normalized_torch, split_camera_vector_torch


def _camera_parameters(cameras):
    return split_camera_vector_torch(cameras)


def project_joints(joints, cameras):
    """Project B×J×3 furniture-frame joints to B×V×J×2 normalized image coordinates."""
    return project_normalized_torch(joints, cameras)
