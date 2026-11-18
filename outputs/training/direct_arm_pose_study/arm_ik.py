"""Fixed-torso SMPL-X arm IK for the calibrated pose comparisons."""

import torch
from torch.nn.functional import normalize

from azimuth.body import JOINT_COUNT, JOINT_INDEX, axis_angle_to_matrix


SHOULDERS = (JOINT_INDEX['left_shoulder'], JOINT_INDEX['right_shoulder'])
ELBOWS = (JOINT_INDEX['left_elbow'], JOINT_INDEX['right_elbow'])
WRISTS = (JOINT_INDEX['left_wrist'], JOINT_INDEX['right_wrist'])
ARM_JOINTS = (*SHOULDERS, *ELBOWS)


def _arm_frames(body, pose, translation):
    """Cache the unchanged shoulder centres and their parents' world rotations."""
    parents = body.parents
    shoulder_parents = [parents[joint - 1] for joint in SHOULDERS]
    limit = max(shoulder_parents)
    local = axis_angle_to_matrix(pose[:, :limit + 1])
    offsets = body.joint_offsets.to(pose)
    rotations = [local[:, 0]]
    positions = [body.rest_joints[0].to(pose).expand(len(pose), 3)]
    for joint, parent in enumerate(parents[:limit], 1):
        rotations.append(rotations[parent] @ local[:, joint])
        positions.append(positions[parent] + rotations[parent] @ offsets[joint - 1])
    centres = torch.stack([
        positions[parent] + rotations[parent] @ offsets[joint - 1]
        for joint, parent in zip(SHOULDERS, shoulder_parents, strict=True)
    ], dim=1)
    conversion = body.model_to_chair.to(pose)
    parent_rotations = torch.stack([rotations[p] for p in shoulder_parents], dim=1)
    return (conversion @ parent_rotations, (centres + translation[:, None]) @ conversion.T,
            offsets[[j - 1 for j in ELBOWS]], offsets[[j - 1 for j in WRISTS]])


@torch.no_grad()
def solve_arm_ik(body, q, t, target_points, confidence):
    """Fit four local rotations to elbow L/R, wrist L/R targets in chair metres.

    Observations with zero confidence or nonfinite positions are absent. A
    robust position objective and a small prior keep noisy or ambiguous fits
    close to the given pose. Every non-arm rotation is returned unchanged.
    """
    if (q.ndim != 3 or q.shape[1:] != (JOINT_COUNT, 3) or t.shape != (len(q), 3)
            or target_points.shape != (len(q), 4, 3) or confidence.shape != (len(q), 4)):
        raise ValueError('Expected batched pose, translation, four target points and their confidence')
    if not len(q):
        return q.clone()
    parent, shoulder, upper, lower = _arm_frames(body, q, t.to(q))
    origin = q[:, ARM_JOINTS].flatten(1)
    target = target_points.to(q)
    valid = torch.isfinite(target).all(-1) & torch.isfinite(confidence.to(q))
    weight = torch.where(valid, confidence.to(q).clamp(0., 1.), 0.)
    target = torch.where(valid[..., None], target, 0.)

    # A straight chain has no first-order shortening direction. Try two
    # opposite bend seeds as well as the given pose.
    direction = normalize(lower, dim=-1)
    basis = torch.eye(3, dtype=q.dtype, device=q.device)[direction.abs().argmin(-1)]
    bend = normalize(torch.linalg.cross(direction, basis), dim=-1)
    seed = torch.cat((torch.zeros_like(bend), bend), dim=0).flatten()
    x = torch.stack((origin, origin + seed, origin - seed), dim=1).flatten(0, 1)
    prior, target, weight, parent, shoulder = [v.repeat_interleave(3, dim=0) for v in
                                               (origin, target, weight, parent, shoulder)]

    def points(parameters):
        local = axis_angle_to_matrix(parameters.unflatten(-1, (4, 3)))
        upper_rotation = parent[:, None] @ local[:, :, :2]
        elbow = shoulder[:, None] + (upper_rotation @ upper.unsqueeze(-1)).squeeze(-1)
        wrist = elbow + (upper_rotation @ local[:, :, 2:] @ lower.unsqueeze(-1)).squeeze(-1)
        return torch.cat((elbow, wrist), dim=2)

    robust_scale, regularization, damping = .060, .002, .006
    epsilon = .001
    identity = torch.eye(origin.shape[-1], dtype=q.dtype, device=q.device)
    offsets = epsilon * identity

    def objective(parameters, predicted):
        distance_sq = (predicted - target[:, None]).square().sum(-1)
        robust = 2 * robust_scale**2 * ((1 + distance_sq / robust_scale**2).sqrt() - 1)
        penalty = regularization**2 * (parameters - prior[:, None]).square().sum(-1)
        return (robust * weight[:, None]).sum(-1) + penalty

    for _ in range(24):
        samples = torch.cat((x[:, None], x[:, None] + offsets, x[:, None] - offsets), dim=1)
        samples = points(samples)
        current = samples[:, 0]
        plus, minus = samples[:, 1:].chunk(2, dim=1)
        jacobian = ((plus - minus) / (2 * epsilon)).flatten(2).transpose(1, 2)
        error = target - current
        robust = weight / (1 + error.square().sum(-1) / robust_scale**2).sqrt()
        weighted_transpose = jacobian.transpose(1, 2) * robust.repeat_interleave(3, dim=1)[:, None]
        system = weighted_transpose @ jacobian + (regularization**2 + damping**2) * identity
        change = (weighted_transpose @ error.flatten(1).unsqueeze(-1)).squeeze(-1)
        change += regularization**2 * (prior - x)
        change = torch.linalg.solve(system, change.unsqueeze(-1)).squeeze(-1)
        change *= .65 / change.norm(dim=-1, keepdim=True).clamp_min(.65)
        candidates = x[:, None] + change[:, None] * x.new_tensor([0., 1., .5, .25])[None, :, None]
        best = objective(candidates, points(candidates)).argmin(dim=1)
        next_x = candidates[torch.arange(len(x), device=q.device), best]
        converged = (next_x - x).abs().amax().item() < 1e-4
        x = next_x
        if converged:
            break

    best = objective(x[:, None], points(x[:, None])).reshape(len(q), 3).argmin(dim=1)
    solved = x.reshape(len(q), 3, -1)[torch.arange(len(q), device=q.device), best].unflatten(-1, (4, 3))
    observed = weight[::3, :2].gt(0) | weight[::3, 2:].gt(0)
    result = q.clone()
    result[:, ARM_JOINTS] = torch.where(observed.repeat(1, 2)[..., None], solved, q[:, ARM_JOINTS])
    return result
