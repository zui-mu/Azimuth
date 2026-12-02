"""Continuous furniture-frame angles matching the frozen scoring geometry."""

import torch


ARM_SEGMENTS = ((16, 18), (17, 19), (18, 20), (19, 21))
ARM_NAMES = ('left_upper_arm', 'right_upper_arm', 'left_forearm', 'right_forearm')
AXIS_NAMES = ('right', 'front', 'up', 'left', 'back', 'down')


def _unit(vector):
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector / norm.clamp_min(torch.finfo(vector.dtype).tiny)


def _check_shape(joints, minimum):
    if joints.ndim < 2 or joints.shape[-1] != 3 or joints.shape[-2] < minimum:
        raise ValueError(f'Expected furniture-frame joints [..., J, 3] with J >= {minimum}.')
    if not joints.is_floating_point():
        raise TypeError('Furniture-frame joints must use a floating-point dtype.')


def frozen_lean_deg(joints):
    """Signed forward pitch in degrees for furniture-frame SMPL-X joints.

    The trunk segment is neck minus pelvis. Forward is a horizontal
    quarter-turn of the left-to-right hip vector. Degenerate geometry returns
    NaN. The result has the input batch dimensions, dtype and device.
    """
    _check_shape(joints, 13)
    trunk = joints[..., 12, :] - joints[..., 0, :]
    hips = joints[..., 2, :] - joints[..., 1, :]
    hip_forward = torch.stack((-hips[..., 1], hips[..., 0]), dim=-1)
    forward_shift = (trunk[..., :2] * _unit(hip_forward)).sum(dim=-1)
    pitch = torch.rad2deg(torch.atan2(forward_shift, trunk[..., 2]))
    defined = hip_forward.ne(0).any(dim=-1) & trunk.ne(0).any(dim=-1)
    return pitch.masked_fill(~defined, float('nan'))


def frozen_body_axes(joints):
    """Return reorthogonalized right, front and up unit vectors."""
    _check_shape(joints, 18)
    up = _unit(joints[..., 12, :] - joints[..., 0, :])
    shoulder_right = _unit(joints[..., 17, :] - joints[..., 16, :])
    forward = _unit(torch.cross(up, shoulder_right, dim=-1))
    right = _unit(torch.cross(forward, up, dim=-1))
    return right, forward, up


def frozen_arm_axis_angles_deg(joints):
    """Return continuous angles [..., 4, 6] in ARM_NAMES and AXIS_NAMES order."""
    _check_shape(joints, 22)
    axes = torch.stack(frozen_body_axes(joints), dim=-2)
    axes = torch.cat((axes, -axes), dim=-2)
    segments = torch.stack(
        [joints[..., end, :] - joints[..., start, :] for start, end in ARM_SEGMENTS], dim=-2
    )
    arm_directions = _unit(segments)
    dots = (arm_directions.unsqueeze(-2) * axes.unsqueeze(-3)).sum(dim=-1)
    # atan2 avoids arccos amplification when a limb is almost axis-aligned.
    cross = torch.cross(arm_directions.unsqueeze(-2), axes.unsqueeze(-3), dim=-1)
    sine = torch.linalg.vector_norm(cross, dim=-1)
    angles = torch.rad2deg(torch.atan2(sine, dots))
    defined = segments.ne(0).any(dim=-1).unsqueeze(-1) & axes.ne(0).any(dim=-1).unsqueeze(-2)
    return angles.masked_fill(~defined, float('nan'))
