"""Locally refine a frozen EXP3 pose against registered DWPose pixels."""

from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import torch

from azimuth.body import JOINT_COUNT, axis_angle_to_matrix
from .image_directions import PinholeView


# COCO WholeBody zero-based IDs. Feet use the SMPL-X toe/heel extra-joint
# vertices. The four hand MCPs use anatomical joint centres in digit order
# index, middle, ring, pinky. The hand-crop wrist checks the COCO body wrist.
_BODY = dict(zip(range(5, 17), (16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8), strict=True))
_FEET = {17: 5770, 18: 5780, 19: 8846, 20: 8463, 21: 8474, 22: 8635}
_PALMS = {96: 25, 100: 28, 104: 34, 108: 31, 117: 40, 121: 43, 125: 49, 129: 46}
_FOOT_GROUPS = ((7, (17, 18, 19)), (8, (20, 21, 22)))
_HAND_GROUPS = ((20, 9, 91, (96, 100, 104, 108)), (21, 10, 112, (117, 121, 125, 129)))
_DISTAL_GROUPS = (*_FOOT_GROUPS, *((joint, palm) for joint, _, _, palm in _HAND_GROUPS))

# Local delta bounds in radians (each native component), and seed prior
# coefficients. The larger ankle allowance applies to all three axes.
_JOINT_LIMITS = {
    0: (.22, .065), 1: (.38, .055), 2: (.38, .055),
    4: (.34, .055), 5: (.34, .055), 7: (.72, .018), 8: (.72, .018),
    16: (.38, .055), 17: (.38, .055), 18: (.46, .050), 19: (.46, .050),
    20: (.60, .021), 21: (.60, .021),
}
_TRANSLATION_BOUND_M = .065
_TRANSLATION_PRIOR = 12.
_HINGE_PRIOR = .12
_HINGE_DEADZONE = .12  # sine of the permitted out-of-plane angle
_WRIST_TWIST_PRIOR = .14
_WRIST_TWIST_DEADZONE_RAD = .75
_MIN_DEPTH_M = .05
_SCORE_MIN = (.30, .30, .45)  # body, foot, hand
_GROUP_WEIGHT = (1., .85, .70)
_ROBUST_SCALE_DIAGONAL = (.012, .009, .0075)
_EPIPOLAR_LIMIT_DIAGONAL = (.025, .014, .010)
_MIN_RAY_ANGLE_DEG = 2.5
_MIN_DISTAL_POINTS = 2
_MAIN_WEIGHT = 3.
_MAX_ITERATIONS = 55
_MIN_PAIR_WEIGHT = .05


def _raw_observations(camera, detection):
    """Return full-image DWPose pixels and separate body/distal eligibility."""
    if detection is None:
        return np.zeros((133, 2)), np.zeros(133), np.zeros(133, dtype=bool)
    xy, scores, box = (np.asarray(x, dtype=float) for x in detection)
    if xy.shape != (133, 2) or scores.shape != (133,) or box.shape != (4,):
        raise ValueError('Expected DWPose (133, 2) pixels, (133,) scores and (4,) xyxy box.')
    size = np.array([camera['width'], camera['height']], dtype=float)
    finite = np.isfinite(xy).all(axis=1) & np.isfinite(scores)
    image_valid = finite & (xy >= 0.).all(axis=1) & (xy < size).all(axis=1)
    confidence = np.where(image_valid, np.clip(scores, 0., 1.), 0.)
    extent = box[2:] - box[:2]
    if not np.isfinite(box).all() or np.any(extent <= 0.):
        return xy, confidence, np.zeros(133, dtype=bool)

    # DWPose expands the detector box by 1.25 and fits its 288:384 input.
    # A point on the detector box can be valid. Points at the image or padded
    # crop boundary may instead be hallucinations from truncated extremities.
    margin = max(2., .006 * extent[1])
    center = .5 * (box[:2] + box[2:])
    half = .625 * np.maximum(extent, extent[::-1] * [.75, 4. / 3.])
    interior = (xy >= margin).all(axis=1) & (xy < size - margin).all(axis=1)
    interior &= (np.abs(xy - center) <= half - margin).all(axis=1) & image_valid
    distal = np.zeros(133, dtype=bool)
    distal[17:23] = interior[17:23] & (confidence[17:23] >= _SCORE_MIN[1])
    for _, wrist, crop_wrist, palm in _HAND_GROUPS:
        palm = list(palm)
        usable = np.array(palm)[interior[palm] & (confidence[palm] >= _SCORE_MIN[2])]
        if (len(usable) < 2 or not interior[wrist] or not interior[crop_wrist]
                or min(confidence[wrist], confidence[crop_wrist]) < _SCORE_MIN[2]):
            continue
        distances = np.linalg.norm(xy[usable] - xy[wrist], axis=1)
        length = np.median(distances)
        spread = np.linalg.norm(xy[usable][:, None] - xy[usable][None, :], axis=-1).max()
        if (min(distances) >= 2. and max(distances) <= .20 * extent[1]
                and spread >= max(2., .16 * length)
                and np.linalg.norm(xy[crop_wrist] - xy[wrist]) <= max(3., .45 * length)):
            distal[usable] = True
    return xy, confidence, distal


def _pair_agreement(views, diagonals, pixels, valid, groups):
    """Score pairs by symmetric epipolar distance and reject weak distal parallax."""
    agreement = np.zeros((len(views), len(views), len(groups)))
    inv_k = [np.linalg.inv(view.K) for view in views]
    homogeneous = np.concatenate((np.where(np.isfinite(pixels), pixels, 0.),
                                  np.ones((*pixels.shape[:2], 1))), axis=-1)
    rays = [p @ inverse.T @ view.R for p, inverse, view in zip(homogeneous, inv_k, views, strict=True)]
    rays = [ray / np.linalg.norm(ray, axis=1, keepdims=True) for ray in rays]
    for a, b in combinations(range(len(views)), 2):
        first, second = views[a], views[b]
        relative = second.R @ first.R.T
        x, y, z = second.t - relative @ first.t
        cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        f = inv_k[b].T @ cross @ relative @ inv_k[a]
        lines_b, lines_a = homogeneous[a] @ f.T, homogeneous[b] @ f
        denom_a = np.linalg.norm(lines_a[:, :2], axis=1) * diagonals[a]
        denom_b = np.linalg.norm(lines_b[:, :2], axis=1) * diagonals[b]
        ratio = np.abs((lines_b * homogeneous[b]).sum(axis=1)) / np.maximum(1e-12, np.minimum(denom_a, denom_b))
        factor = np.maximum(0., 1. - (ratio / np.take(_EPIPOLAR_LIMIT_DIAGONAL, groups))**2)**2
        parallax = np.abs((rays[a] * rays[b]).sum(axis=1)) < np.cos(np.deg2rad(_MIN_RAY_ANGLE_DEG))
        usable = valid[a] & valid[b] & (((denom_a > 1e-12) & (denom_b > 1e-12) & parallax) | (groups == 0))
        agreement[a, b] = agreement[b, a] = np.where(usable, factor, 0.)
    return agreement


def _weights(views, diagonals, pixels, confidence, valid, groups, anchored):
    agreement = _pair_agreement(views, diagonals, pixels, valid, groups)
    agreement[agreement < _MIN_PAIR_WEIGHT] = 0.
    weights = valid.astype(float)
    distal = groups != 0
    # A distal point needs an independent corroborating view. In the anchored
    # arm use the main-supported set when one exists, or the agreeing auxiliaries.
    weights[:, distal] = agreement[:, :, distal].max(axis=1)
    if anchored:
        main = agreement[0].max(axis=0) > 0.
        weights[1:, distal & main] = agreement[0, 1:][:, distal & main]
        weights[1:, ~distal & valid[0]] = agreement[0, 1:][:, ~distal & valid[0]]
        weights[0] *= _MAIN_WEIGHT
    strength = np.sqrt(confidence) * np.take(_GROUP_WEIGHT, groups)
    return weights * strength


def _point_positions(body, q, t, point_ids):
    joint_map = _BODY | _PALMS
    foot_ids = [i for i in point_ids if i in _FEET]
    vertices, joints = body(q, t, mesh=bool(foot_ids), vertex_indices=[_FEET[i] for i in foot_ids])
    foot_row = {point_id: k for k, point_id in enumerate(foot_ids)}
    return torch.stack([vertices[foot_row[i]] if i in foot_row else joints[joint_map[i]] for i in point_ids])


def _quaternion(delta):
    angle = torch.linalg.vector_norm(delta, dim=-1, keepdim=True) * .5
    return torch.cos(angle), .5 * torch.sinc(angle / torch.pi) * delta


def _compose(seed_w, seed_xyz, delta):
    """Right-compose a local change and return a canonical axis-angle."""
    w, xyz = _quaternion(delta)
    composed_w = seed_w * w - (seed_xyz * xyz).sum(dim=-1, keepdim=True)
    composed_xyz = seed_w * xyz + w * seed_xyz + torch.linalg.cross(seed_xyz, xyz)
    # A canonical representative avoids the singularity at 2*pi. Frozen
    # rotations are written back verbatim for joints with a zero increment.
    sign = torch.where(composed_w < 0., -1., 1.)
    composed_xyz = sign * composed_xyz
    length = torch.linalg.vector_norm(composed_xyz, dim=-1, keepdim=True).clamp_min(1e-7)
    return composed_xyz * (2. * torch.atan2(length, composed_w.abs()) / length)


def _anatomy_priors(body, seed, joints):
    """Weak knee/elbow bending planes and an axial wrist-twist prior."""
    hinge = [(joints.index(joint), child, axis) for joint, child, axis in
             ((4, 7, 0), (5, 8, 0), (18, 20, 1), (19, 21, 1)) if joint in joints]
    slot, child, axis = zip(*hinge, strict=True)
    rest = torch.nn.functional.normalize(body.joint_offsets[[j - 1 for j in child]], dim=1)
    normal = torch.eye(3, dtype=seed.dtype, device=seed.device)[list(axis)]
    normal = torch.nn.functional.normalize(normal - (normal * rest).sum(1, keepdim=True) * rest, dim=1)

    def off_plane(q):
        moved = (axis_angle_to_matrix(q[list(slot)]) @ rest[..., None]).squeeze(-1)
        return (moved * normal).sum(1).abs()

    hinge_limit = off_plane(seed).clamp_min(_HINGE_DEADZONE)
    wrists = [j for j in (20, 21) if j in joints]
    wrist_slots = [joints.index(j) for j in wrists]
    wrist_axis = torch.nn.functional.normalize(body.joint_offsets[[j - 1 for j in wrists]], dim=1)

    def wrist_twist(q):
        w, xyz = _quaternion(q[wrist_slots])
        return 2. * torch.atan2((xyz * wrist_axis).sum(1).abs(), w[:, 0].abs().clamp_min(1e-7))

    wrist_limit = wrist_twist(seed).clamp_min(_WRIST_TWIST_DEADZONE_RAD)

    def penalty(q):
        return (_HINGE_PRIOR * (off_plane(q) - hinge_limit).clamp_min(0.).square().sum()
                + _WRIST_TWIST_PRIOR * (wrist_twist(q) - wrist_limit).clamp_min(0.).square().sum())

    return penalty


@torch.inference_mode(False)
@torch.enable_grad()
def fit_orientation(body, q, t, cameras, raw, *, anchored=False, use_distal=True):
    """Return (native q[55,3], native t[3], JSON-safe diagnostics).

    Cameras follow EXP3 order (main first) with furniture-to-camera K/R/t
    and width/height in pixels. ``raw[id]`` is the unmodified DWPose tuple
    ``(xy, scores, box)`` or None. Shape and bone lengths come from ``body``.
    ``use_distal=False`` keeps the same optimiser degrees of freedom and
    removes the foot and palm observation terms.
    """
    started = perf_counter()
    q = np.asarray(q, dtype=np.float32)
    t = np.asarray(t, dtype=np.float32)
    if q.shape != (JOINT_COUNT, 3) or t.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(t).all():
        raise ValueError('Expected finite native q[55,3] and t[3].')
    cameras = list(cameras)
    view_ids = [camera['id'] for camera in cameras]
    if not cameras or len(set(view_ids)) != len(cameras):
        raise ValueError('Expected registered cameras with unique view IDs.')
    sizes = np.array([[c['width'], c['height']] for c in cameras], dtype=float)
    if not np.all(np.isfinite(sizes) & (sizes > 0.)):
        raise ValueError('Camera image dimensions must be finite and positive.')
    views = [PinholeView(camera) for camera in cameras]
    point_ids = list(_BODY | _FEET | _PALMS) if use_distal else list(_BODY)
    groups = np.array([0 if i in _BODY else 1 if i in _FEET else 2 for i in point_ids])
    pixels, confidence, distal = (np.stack(values)[:, point_ids] for values in
                                  zip(*(_raw_observations(c, raw[c['id']]) for c in cameras), strict=True))
    valid = np.where(groups == 0, confidence >= _SCORE_MIN[0], distal)
    diagonals = np.linalg.norm(sizes, axis=1)
    weights = _weights(views, diagonals, pixels, confidence, valid, groups, anchored)
    tensor = body.template.new_tensor
    seed_q, seed_t = tensor(q), tensor(t)
    with torch.no_grad():
        seed_points = _point_positions(body, seed_q, seed_t, point_ids).cpu().numpy()
    for i, view in enumerate(views):
        weights[i, (seed_points @ view.R[2] + view.t[2]) <= _MIN_DEPTH_M] = 0.

    supported = []
    for joint, ids in _DISTAL_GROUPS:
        columns = [point_ids.index(i) for i in ids if i in point_ids]
        retained = (weights[:, columns] > 0.).sum(0) >= 2
        weights[:, columns] *= retained
        if retained.sum() >= _MIN_DISTAL_POINTS:
            supported.append(joint)
        else:
            weights[:, columns] = 0.
    joints = sorted(_JOINT_LIMITS)
    vi, pi = np.nonzero(weights)
    diagnostics = dict(
        anchored=bool(anchored), use_distal=bool(use_distal), view_ids=view_ids,
        active_joints=[], supported_distal_joints=supported, observations=[],
        point_ids=dict(body_joint=_BODY.copy(), foot_vertex=_FEET.copy(), palm_joint=_PALMS.copy(),
                       wrist_consensus=[[wrist, crop] for _, wrist, crop, _ in _HAND_GROUPS]),
        config=dict(score_min=_SCORE_MIN, group_weight=_GROUP_WEIGHT,
                    robust_scale_diagonal=_ROBUST_SCALE_DIAGONAL, epipolar_limit_diagonal=_EPIPOLAR_LIMIT_DIAGONAL,
                    min_ray_angle_deg=_MIN_RAY_ANGLE_DEG, min_distal_points=_MIN_DISTAL_POINTS,
                    main_weight=_MAIN_WEIGHT, joint_delta_bound_rad={i: p[0] for i, p in _JOINT_LIMITS.items()},
                    joint_prior={i: p[1] for i, p in _JOINT_LIMITS.items()}, translation_bound_m=_TRANSLATION_BOUND_M,
                    translation_prior=_TRANSLATION_PRIOR, hinge_prior=_HINGE_PRIOR,
                    hinge_deadzone_sine=_HINGE_DEADZONE, wrist_twist_prior=_WRIST_TWIST_PRIOR,
                    wrist_twist_deadzone_rad=_WRIST_TWIST_DEADZONE_RAD, min_depth_m=_MIN_DEPTH_M,
                    min_pair_weight=_MIN_PAIR_WEIGHT, max_iterations=_MAX_ITERATIONS),
        eligible_counts={view_ids[i]: int(row.sum()) for i, row in enumerate(valid)},
        observations_used=int(len(vi)),
    )

    def finish(q_out, t_out, status):
        diagnostics.update(status=status, elapsed_s=perf_counter() - started)
        return q_out.copy(), t_out.copy(), diagnostics

    body_support = weights[:, groups == 0] > 0.
    if body_support.any(0).sum() < 4 or body_support.any(1).sum() < 2:
        return finish(q, t, 'insufficient_body_observations')
    diagnostics['active_joints'] = joints
    # Make the forward pass use only retained vertices and joint landmarks.
    retained, pi = np.unique(pi, return_inverse=True)
    used_points = [point_ids[i] for i in retained]
    observed = tensor(pixels[vi, retained[pi]])
    k, r, shift = (tensor(np.stack([getattr(view, key) for view in views])[vi]) for key in ('K', 'R', 't'))
    scale = tensor(diagonals[vi] * np.take(_ROBUST_SCALE_DIAGONAL, groups[retained[pi]]))
    weight = tensor(weights[vi, retained[pi]])
    joint_index = torch.as_tensor(joints, device=seed_q.device)
    seed_w, seed_xyz = _quaternion(seed_q[joint_index])
    prior = tensor([_JOINT_LIMITS[i][1] for i in joints])
    anatomy = _anatomy_priors(body, seed_q[joint_index], joints)

    def evaluate(delta):
        local, shift_delta = delta[:-3].reshape(-1, 3), delta[-3:]
        changed = _compose(seed_w, seed_xyz, local)
        pose = seed_q.index_copy(0, joint_index, changed)
        points = _point_positions(body, pose, seed_t + shift_delta, used_points)
        camera_points = (r @ points[pi, :, None]).squeeze(-1) + shift
        depth = camera_points[:, 2]
        projected = (k @ camera_points[..., None]).squeeze(-1)[:, :2] / depth.clamp_min(_MIN_DEPTH_M)[:, None]
        residual_sq = (projected - observed).square().sum(dim=1)
        robust = (1. + residual_sq / scale.square()).sqrt() - 1.
        image_loss = (weight * robust).sum() / weight.sum()
        loss = (image_loss + (prior * local.square().sum(1)).sum() + anatomy(changed)
                + _TRANSLATION_PRIOR * shift_delta.square().sum()
                + 100. * (_MIN_DEPTH_M - depth).clamp_min(0.).square().sum())
        return loss, image_loss, pose, residual_sq.sqrt(), depth

    def objective(x):
        delta = tensor(x).requires_grad_()
        loss = evaluate(delta)[0]
        gradient, = torch.autograd.grad(loss, delta)
        return float(loss.detach()), gradient.detach().cpu().numpy().astype(float)

    bounds = [(-_JOINT_LIMITS[j][0], _JOINT_LIMITS[j][0]) for j in joints for _ in range(3)]
    bounds += [(-_TRANSLATION_BOUND_M, _TRANSLATION_BOUND_M)] * 3
    initial = np.zeros(len(bounds))
    result = minimize(objective, initial, method='L-BFGS-B', jac=True, bounds=bounds,
                      options=dict(maxiter=_MAX_ITERATIONS, ftol=1e-7, gtol=1e-4))
    with torch.no_grad():
        before, image_before, _, residual_before, _ = evaluate(tensor(initial))
        after, image_after, pose, residual_after, depth = evaluate(tensor(result.x))
    accepted = bool(torch.isfinite(after) and torch.isfinite(pose).all() and (depth > _MIN_DEPTH_M).all()
                    and after < before - 1e-6 and image_after < image_before)
    after_pixels = (residual_after if accepted else residual_before).cpu().tolist()
    diagnostics.update(
        iterations=int(result.nit), evaluations=int(result.nfev), optimizer_message=str(result.message),
        objective_before=float(before), objective_after=float(after if accepted else before),
        image_loss_before=float(image_before), image_loss_after=float(image_after if accepted else image_before),
        observations=[dict(view_id=view_ids[v], point_id=used_points[p], weight=float(w),
                           before_px=a, after_px=b) for v, p, w, a, b in
                      zip(vi, pi, weight.cpu().tolist(), residual_before.cpu().tolist(), after_pixels, strict=True)],
    )
    if not accepted:
        return finish(q, t, 'seed_retained')
    q_out = pose.cpu().numpy()
    # The optimizer works on SO(3). Keep equivalent serialized axes near the
    # frozen seed across the pi seam for consumers of the native pose archive.
    angles = q_out[joints]
    unit = angles / np.maximum(np.linalg.norm(angles, axis=1, keepdims=True), 1e-7)
    turns = np.rint(((q[joints] - angles) * unit).sum(1) / (2. * np.pi))
    q_out[joints] = angles + (2. * np.pi * turns[:, None]) * unit
    unchanged = np.all(result.x[:-3].reshape(-1, 3) == 0., axis=1)
    q_out[np.asarray(joints)[unchanged]] = q[np.asarray(joints)[unchanged]]
    return finish(q_out, t + result.x[-3:].astype(np.float32), 'refined')
