"""Differentiable SMPL-X for a fixed neutral template in the chair frame."""

import numpy as np
import torch
from torch import nn


# Axis order is native SMPL-X (x, y, z) to the chair's (-x, z, y).
MODEL_TO_CHAIR = np.array(
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32
)
JOINT_INDEX = {
    "pelvis": 0,
    "left_hip": 1,
    "right_hip": 2,
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "left_foot": 10,
    "right_foot": 11,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
}
JOINT_COUNT = 55
POSE_SLICES = {
    "global_orient": slice(0, 1),
    "body_pose": slice(1, 22),
    "jaw_pose": slice(22, 23),
    "leye_pose": slice(23, 24),
    "reye_pose": slice(24, 25),
    "left_hand_pose": slice(25, 40),
    "right_hand_pose": slice(40, 55),
}


def axis_angle_to_matrix(angles):
    """Evaluate Rodrigues' formula with a finite derivative at zero angle."""
    x, y, z = angles.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    skew = skew.reshape(*angles.shape[:-1], 3, 3)
    theta_over_pi = torch.linalg.vector_norm(angles, dim=-1, keepdim=True)[..., None] / torch.pi
    sine_term = torch.sinc(theta_over_pi)
    cosine_term = 0.5 * torch.sinc(0.5 * theta_over_pi).square()
    identity = torch.eye(3, dtype=angles.dtype, device=angles.device)
    return identity + sine_term * skew + cosine_term * (skew @ skew)


class BodyModel(nn.Module):
    """Evaluate official neutral SMPL-X joints and pose-corrected skinning."""

    def __init__(self, model_path):
        super().__init__()
        with np.load(model_path, allow_pickle=False) as archive:
            template = torch.as_tensor(archive["v_template"], dtype=torch.float32)
            regressor = torch.as_tensor(archive["J_regressor"], dtype=torch.float32)
            rest_joints = regressor @ template
            weights = torch.as_tensor(archive["weights"], dtype=torch.float32)
            pose_basis = torch.as_tensor(archive["posedirs"], dtype=torch.float32)
            parents = archive["kintree_table"][0].astype(np.int64)
            hands = np.concatenate((archive["hands_meanl"], archive["hands_meanr"]))
            self.faces = archive["f"].astype(np.int64)

        self.parents = tuple(int(parent) for parent in parents[1:])
        if len(self.parents) != JOINT_COUNT - 1 or any(
            not 0 <= parent < child for child, parent in enumerate(self.parents, 1)
        ):
            raise ValueError("Expected the ordered 55-joint SMPL-X kinematic tree.")

        self.register_buffer("template", template)
        self.register_buffer("weights", weights)
        self.register_buffer("rest_joints", rest_joints)
        self.register_buffer("hand_mean", torch.as_tensor(hands, dtype=torch.float32).reshape(30, 3))
        self.register_buffer("joint_offsets", rest_joints[1:] - rest_joints[parents[1:]])
        self.register_buffer("pose_basis", pose_basis.reshape(template.shape[0] * 3, -1))
        self.register_buffer("model_to_chair", torch.from_numpy(MODEL_TO_CHAIR.copy()))

    def forward(self, pose, transl, *, mesh=True, vertex_indices=None):
        """Return vertices and 55 joint centers in metres in the chair frame."""
        if pose.shape != (JOINT_COUNT, 3) or transl.shape != (3,):
            raise ValueError("Expected 55 native joint rotations and one native translation.")

        local_rotations = axis_angle_to_matrix(pose)
        rotations = [local_rotations[0]]
        positions = [self.rest_joints[0]]
        for index, parent in enumerate(self.parents, 1):
            parent_rotation = rotations[parent]
            rotations.append(parent_rotation @ local_rotations[index])
            positions.append(positions[parent] + parent_rotation @ self.joint_offsets[index - 1])
        posed_joints = torch.stack(positions)
        chair_joints = (posed_joints + transl) @ self.model_to_chair.T
        if not mesh:
            return None, chair_joints

        # Pose blendshapes supplement the skeleton before linear blend skinning.
        identity = torch.eye(3, dtype=pose.dtype, device=pose.device)
        pose_feature = (local_rotations[1:] - identity).flatten()
        template, basis, weights = self.template, self.pose_basis, self.weights
        if vertex_indices is not None:
            template = template[vertex_indices]
            weights = weights[vertex_indices]
            basis = basis.reshape(-1, 3, pose_feature.numel())[vertex_indices].reshape(-1, pose_feature.numel())
        corrected = template + (basis @ pose_feature).reshape_as(template)
        global_rotations = torch.stack(rotations)
        offsets = posed_joints - (global_rotations @ self.rest_joints.unsqueeze(-1)).squeeze(-1)
        blended_rotations = (weights @ global_rotations.flatten(1)).reshape(-1, 3, 3)
        deformed = (blended_rotations @ corrected.unsqueeze(-1)).squeeze(-1) + weights @ offsets
        return (deformed + transl) @ self.model_to_chair.T, chair_joints


def load_pose(path):
    """Read a saved neutral SMPL-X pose and translation in native axes."""
    with np.load(path, allow_pickle=False) as archive:
        if np.any(archive["betas"]) or np.any(archive["expression"]):
            raise ValueError("Expected fixed neutral SMPL-X shape and expression.")
        if archive["use_pca"].item() or not archive["flat_hand_mean"].item():
            raise ValueError("Expected literal hand axis-angles without a PCA basis or mean offset.")
        if not np.array_equal(archive["model_to_chair"], MODEL_TO_CHAIR):
            raise ValueError("Unexpected model-to-chair axis conversion.")
        pose = np.empty((JOINT_COUNT, 3), dtype=np.float32)
        for name, indices in POSE_SLICES.items():
            pose[indices] = archive[name].reshape(pose[indices].shape)
        transl = np.array(archive["transl"], dtype=np.float32).reshape(3)
    if not np.isfinite(pose).all() or not np.isfinite(transl).all():
        raise ValueError("Pose and translation must be finite.")
    return pose, transl


def save_pose(path, pose, transl):
    """Write the neutral pose in the same format as the reference pose archive."""
    pose = np.asarray(pose, dtype=np.float32).reshape(JOINT_COUNT, 3)
    transl = np.asarray(transl, dtype=np.float32).reshape(1, 3)
    if not np.isfinite(pose).all() or not np.isfinite(transl).all():
        raise ValueError("Pose and translation must be finite.")
    np.savez(
        path,
        **{name: pose[indices].reshape(1, -1) for name, indices in POSE_SLICES.items()},
        transl=transl,
        betas=np.zeros((1, 10), dtype=np.float32),
        expression=np.zeros((1, 10), dtype=np.float32),
        model_to_chair=MODEL_TO_CHAIR,
        use_pca=False,
        flat_hand_mean=True,
    )
