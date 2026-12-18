"""Differentiable SMPL-X for a fixed neutral template in the chair frame."""

import numpy as np
import torch
from torch import nn

from azimuth.core.coordinates import MODEL_TO_CHAIR
from azimuth.core.rotations import axis_angle_to_matrix
from azimuth.human import kinematics, skinning
from azimuth.human.model import load_template
from azimuth.human.pose import POSE_SLICES
from azimuth.human.serialization import load_pose_archive, save_pose_archive
from azimuth.human.skeleton import JOINT_COUNT, JOINT_INDEX, Skeleton, validate_vertex_indices as kinematics_validate_vertex_indices


class BodyModel(nn.Module):
    """Evaluate official neutral SMPL-X joints and pose-corrected skinning."""

    def __init__(self, model_path, *, expected_sha256=None):
        super().__init__()
        data = load_template(model_path, expected_sha256=expected_sha256)
        template = torch.as_tensor(data.v_template, dtype=torch.float32)
        regressor = torch.as_tensor(data.J_regressor, dtype=torch.float32)
        rest_joints = regressor @ template
        weights = torch.as_tensor(data.weights, dtype=torch.float32)
        pose_basis = torch.as_tensor(data.posedirs, dtype=torch.float32)
        parents = data.parents
        hands = np.concatenate((data.hands_meanl, data.hands_meanr))
        self.faces = data.faces
        self.parents = tuple(int(parent) for parent in parents)
        if len(self.parents) != JOINT_COUNT - 1 or any(
            not 0 <= parent < child for child, parent in enumerate(self.parents, 1)
        ):
            raise ValueError("Expected the ordered 55-joint SMPL-X kinematic tree.")
        self.register_buffer("template", template)
        self.register_buffer("weights", weights)
        self.register_buffer("rest_joints", rest_joints)
        self.register_buffer("hand_mean", torch.as_tensor(hands, dtype=torch.float32).reshape(30, 3))
        self.register_buffer("joint_offsets", rest_joints[1:] - rest_joints[list(self.parents)])
        self.register_buffer("pose_basis", pose_basis.reshape(template.shape[0] * 3, -1))
        self.register_buffer("model_to_chair", torch.from_numpy(MODEL_TO_CHAIR.copy()))
        self.template_identity = data.identity.as_dict()
        self.template_path = data.identity.path
        self.template_sha256 = data.identity.sha256

    def skeleton(self):
        return Skeleton(parents=self.parents, rest_joints=self.rest_joints.detach().cpu().numpy())

    def forward(self, pose, transl, *, mesh=True, vertex_indices=None):
        """Return vertices and 55 joint centers in metres in the chair frame."""
        if not isinstance(pose, torch.Tensor) or not isinstance(transl, torch.Tensor):
            raise ValueError("Pose and translation must be torch tensors")
        if pose.shape != (55, 3) or transl.shape != (3,):
            raise ValueError("Expected 55 native joint rotations and one native translation.")
        if not pose.is_floating_point() or not transl.is_floating_point():
            raise ValueError("Pose and translation must be floating point")
        if pose.device != transl.device:
            raise ValueError("Pose and translation must share a device")
        if not bool(torch.isfinite(pose).all()) or not bool(torch.isfinite(transl).all()):
            raise ValueError("Pose and translation must be finite")
        if vertex_indices is not None:
            vertex_indices = kinematics_validate_vertex_indices(vertex_indices)

        local_rotations = kinematics.local_rotations(pose)
        global_rotations, posed_joints = kinematics.forward_skeleton(
            local_rotations, self.parents, self.rest_joints, self.joint_offsets)
        chair_joints = (posed_joints + transl) @ self.model_to_chair.T
        if not mesh:
            return None, chair_joints

        deformed = skinning.skin_vertices(
            self.template, self.pose_basis, self.weights, local_rotations, global_rotations,
            posed_joints, self.rest_joints, vertex_indices=vertex_indices)
        return (deformed + transl) @ self.model_to_chair.T, chair_joints

    def forward_batch(self, poses, translations, *, mesh=True):
        return kinematics.forward_batch(self, poses, translations, mesh=mesh)


def load_pose(path):
    """Read a saved neutral SMPL-X pose and translation in native axes."""
    archive = load_pose_archive(path)
    return archive.pose, archive.translation


def save_pose(path, pose, transl):
    """Write the neutral pose in the same format as the reference pose archive."""
    return save_pose_archive(path, pose, transl)


__all__ = [
    "JOINT_INDEX", "JOINT_COUNT", "POSE_SLICES", "MODEL_TO_CHAIR", "axis_angle_to_matrix",
    "BodyModel", "load_pose", "save_pose",
]
