"""Image-guided, foot-anchored starts for a bilateral table brace."""

import numpy as np
from scipy.spatial.transform import Rotation

from .boundary_funnel import decode
from .hand_seed import _SUPPORT_FLEX_DEG, _world_rotations, dress_hands
from .jaw_cleanup import _blocking, _face_groups, _raw_pairs, _regressions, clean
from .p5b_route_a import joints_only
from .seeds import _LEGS, _leg_frames


SIDES = ('left', 'right')
GROUND_GAP_M = .001


def image_arm_directions(points):
    directions = {}
    for index, side in enumerate(SIDES):
        run = [points.get(key, {}) for key in (5+index, 7+index, 9+index)]
        if any(row.get('point_m') is None for row in run):
            continue
        if len(set.intersection(*(set(row.get('support') or ()) for row in run))) < 2:
            continue
        vectors = np.diff([row['point_m'] for row in run], axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        if np.isfinite(lengths).all() and np.all(lengths > 1.e-6):
            directions[side] = vectors / lengths[:, None]
    return directions


def _align_feet(body, q, joints, rest, ankles, feet_world, axes):
    frames = _world_rotations(body, q)
    for index, (hip, knee, ankle, toe) in enumerate(_LEGS):
        thigh, shin = axes @ (rest[knee]-rest[hip]), axes @ (rest[ankle]-rest[knee])
        # Bias the hinge toward the knee direction already visible in the source pose.
        pole = joints[knee]-joints[hip]
        pole += .15 * np.linalg.norm(thigh) * feet_world[:, 2]
        upper, lower = _leg_frames(joints[hip], ankles[index], pole, thigh, shin)
        hip_world, knee_local = upper @ axes, axes.T @ lower @ axes
        q[hip] = Rotation.from_matrix(frames[0].T @ hip_world).as_rotvec()
        q[knee] = Rotation.from_matrix(knee_local).as_rotvec()
        q[ankle] = Rotation.from_matrix((hip_world @ knee_local).T @ feet_world).as_rotvec()
        q[toe] = 0.


def _lean_to_reach(body, q, t, joints, rest, goals, lateral):
    """Look for a common arm reach inside a small pitch range from the image."""
    lengths = np.linalg.norm(np.diff(rest[[[16, 18, 20], [17, 19, 21]]], axis=1), axis=2)
    a, b = lengths.T
    reach = np.sqrt(a*a + b*b + 2*a*b*np.cos(np.deg2rad(_SUPPORT_FLEX_DEG[0])))

    def excess(shoulders):
        return float(np.maximum(np.linalg.norm(goals-shoulders, axis=1)-reach, 0.).sum())

    best, best_excess = q, excess(joints[16:18])
    if best_excess < .001:
        return q
    parent = _world_rotations(body, q)[0]
    pitch_axis = parent.T @ lateral
    anchor = Rotation.from_rotvec(q[3])
    for degrees in (-4., 4., -8., 8., -12., 12.):
        trial = q.copy()
        trial[3] = (Rotation.from_rotvec(np.deg2rad(degrees)*pitch_axis)*anchor).as_rotvec()
        violation = excess(joints_only(body, trial, t)[16:18])
        if violation < best_excess:
            best, best_excess = trial, violation
        if best_excess < .001:
            break
    return best


def coupled_seed(body, cad, q, t, graph, points, *, forward_reach=False):
    """Anchor both target soles and aim the palms without raising the grounded root."""
    by_part = {edge['body_part']: edge for edge in graph}
    soles = [by_part[f'{side}_sole'] for side in SIDES]
    palms = [by_part[f'{side}_palm'] for side in SIDES]
    if any(e['surface'] != 'ground' or e['role'] != 'support' for e in soles):
        raise ValueError('Coupled brace seeding requires two ground support soles.')

    q, t = q.copy(), t.copy()
    _, joints = decode(body, q, t)
    axes = body.model_to_chair.numpy().astype(float)
    rest = body.rest_joints.numpy().astype(float)
    template = body.template.numpy().astype(float)
    across = joints[2, :2] - joints[1, :2]
    heading = np.arctan2(across[1], across[0])
    feet_world = Rotation.from_rotvec([0., 0., heading]).as_matrix() @ axes
    forward = feet_world[:, 2]
    weights = body.weights.numpy()
    ankle_targets = joints[[7, 8]].astype(float)
    foot_ids = []
    height_limits = []
    for index, (hip, knee, ankle, toe) in enumerate(_LEGS):
        ids = np.flatnonzero(weights[:, ankle] + weights[:, toe] > .5)
        foot_ids.append(ids)
        relative_skin = (template[ids] - rest[ankle]) @ feet_world.T
        ankle_targets[index, 2] = GROUND_GAP_M-relative_skin[:, 2].min()
        observed = points.get(15+index, {}).get('point_m')
        thigh, shin = rest[knee]-rest[hip], rest[ankle]-rest[knee]
        reach = np.linalg.norm(thigh)+np.linalg.norm(shin)
        if observed is not None:
            move = np.asarray(observed)[:2]-ankle_targets[index, :2]
            ankle_targets[index, :2] += move * min(1., .07*reach/max(np.linalg.norm(move), 1.e-8))
        # Housing a modest knee bend preserves a natural standing chain at target scale.
        lateral = ankle_targets[index, :2]-joints[hip, :2]
        flex = (42., 18. if forward_reach else 11., 3.)
        folded = thigh + Rotation.from_euler('x', flex, degrees=True).apply(shin)
        available = np.maximum(0., np.sum(folded**2, axis=1)-lateral @ lateral)
        height_limits.append(ankle_targets[index, 2]+np.sqrt(available)-joints[hip, 2])
    lower, preferred, upper = np.asarray(height_limits).T
    root_dz = min(max(preferred.min(), lower.max()), upper.min())
    t += axes.T @ [0., 0., root_dz]
    joints[:, 2] += root_dz
    # Posed skin, including pose correctives, can differ from the rest-foot offset.
    for _ in range(3):
        _align_feet(body, q, joints, rest, ankle_targets, feet_world, axes)
        vertices, _ = decode(body, q, t)
        discrepancy = np.array([GROUND_GAP_M-vertices[ids, 2].min() for ids in foot_ids])
        if np.max(np.abs(discrepancy)) < .0002:
            break
        ankle_targets[:, 2] += discrepancy

    vertices, joints = decode(body, q, t)
    targets = []
    goals = []
    for index, edge in enumerate(palms):
        wrist = 20+index
        shift = vertices[edge['samples']].mean(axis=0)-joints[wrist]
        hit = np.asarray(points[9+index]['point_m']) + shift
        if forward_reach:
            # Slide in the facing direction by a fraction of the measured forearm.
            hit += .12 * np.linalg.norm(rest[wrist]-rest[18+index]) * forward
        landing = cad.nearest(hit[None], edge['surface']).closest_m[0]
        targets.append(dict(edge, target_xyz_m=landing.tolist()))
        goals.append(landing-shift)
    q = _lean_to_reach(body, q, t, joints, rest, goals, feet_world[:, 0])
    directions = image_arm_directions(points)
    fitted = dress_hands(body, cad, targets, (), q, t, arm_directions=directions)
    if not (forward_reach and directions):
        return fitted, t

    # The raw wrist-to-skin offset is estimated under uncertain twist. Correct the
    # lateral landing once using the resulting wrist and the image rays at target lengths.
    wrists = joints_only(body, fitted, t)
    across = feet_world[:, 0]
    for index, side in enumerate(SIDES):
        if side not in directions:
            continue
        shoulder, elbow, wrist = 16+index, 18+index, 20+index
        bone_lengths = np.linalg.norm(np.diff(rest[[shoulder, elbow, wrist]], axis=0), axis=1)
        observed_wrist = wrists[shoulder] + bone_lengths @ directions[side]
        correction = (observed_wrist-wrists[wrist]) @ across
        limit = .16 * bone_lengths[1]
        hit = np.asarray(targets[index]['target_xyz_m']) + np.clip(correction, -limit, limit)*across
        targets[index]['target_xyz_m'] = cad.nearest(hit[None], palms[index]['surface']).closest_m[0].tolist()
    return dress_hands(body, cad, targets, (), q, t, arm_directions=directions), t


def clean_oral_seed(verifier, cad, q, t, contacts, certificate):
    """Apply the established jaw guard, with a seed-only jaw×jaw check."""
    blocking = _blocking(certificate)
    if not blocking:
        return q, certificate, None
    labels = verifier.face_labels
    groups = _face_groups(blocking, labels)
    if (15, 22) in groups.values():
        return clean(verifier.body, verifier, cad, q, t, contacts, certificate)
    oral = {pair for pair, names in groups.items() if names == (22, 22)}
    if not oral:
        return q, certificate, None
    raw = _raw_pairs(certificate)
    trace = dict(applied=False, reason='jaw_only_opening_rejected', attempts=[])
    for degrees in (.5, 1., 1.5, 2., 2.5, 3.):
        if not 0. <= q[22, 0] < np.deg2rad(degrees):
            continue
        trial = q.copy()
        angle = np.asarray(np.deg2rad(degrees), dtype=q.dtype)
        trial[22, 0] = np.nextafter(angle, np.asarray(0., dtype=q.dtype))
        proof = verifier.evaluate(trial, t, cad, contacts)
        reasons, _ = _regressions(certificate, proof, contacts, raw, blocking, oral, labels)
        new = _blocking(proof)
        if new is None or (22, 22) in _face_groups(new, labels).values():
            reasons.append('jaw_only_still_intersecting')
        trace['attempts'].append(dict(jaw_x_deg=degrees, rejected_by=reasons))
        if not reasons:
            return trial, proof, dict(trace, applied=True, reason='jaw_only_cleared',
                                      selected_jaw_x_deg=degrees)
    return q, certificate, trace


def image_arm_error(joints, directions):
    angles = []
    for index, side in enumerate(SIDES):
        if side not in directions:
            continue
        segments = np.diff(joints[[16+index, 18+index, 20+index]], axis=0)
        vectors = segments / np.linalg.norm(segments, axis=1).clip(1.e-8)[:, None]
        angles.extend(np.rad2deg(np.arccos(np.clip((vectors*directions[side]).sum(axis=1), -1., 1.))))
    return float(np.mean(angles)) if angles else None
