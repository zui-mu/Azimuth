"""Deterministic analytical whole-body seeds from finite support geometry."""

from numbers import Integral

import numpy as np
from scipy.spatial.transform import Rotation
import torch


_UP = np.array([0., 0., 1.])
_FORWARD = np.array([0., 1., 0.])
_LATERAL = np.array([1., 0., 0.])
_EYE = np.eye(3)
_SIDES = ("left", "right")
_LEGS = ((1, 4, 7, 10), (2, 5, 8, 11))
_ARMS = ((16, 18, 20), (17, 19, 21))
# Lateral shift, depth shift, stance width, torso tilt and free-root height.
_VARIANTS = (
    (0., 0., 1., 0., 0.),
    (-.045, .048, 1.22, 7., -.035),
    (.048, -.044, .86, -6., .022),
    (0., .085, 1.12, 11., -.068),
    (-.072, -.028, .93, 3., -.03),
    (.071, .031, 1.27, -3., -.055),
    (-.02, -.081, 1.15, -9., .02),
    (.024, .065, .80, 5., -.093),
)
_PARTS = ("pelvis", "back", *(f"{side}_{kind}" for side in _SIDES for kind in ("sole", "palm")))
_SEED_GAP_M = .004


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _perpendicular(vector, axis):
    direction = axis - (axis @ vector) * vector
    if np.linalg.norm(direction) < 1e-8:
        axis = _EYE[np.argmin(np.abs(vector))]
        direction = axis - (axis @ vector) * vector
    return _unit(direction)


def _frame(direction, perpendicular_hint):
    direction = _unit(direction)
    cross_axis = _perpendicular(direction, perpendicular_hint)
    return np.column_stack((direction, cross_axis, np.cross(direction, cross_axis)))


def _between(source, target):
    source, target = _unit(source), _unit(target)
    axis = np.cross(source, target)
    length = np.linalg.norm(axis)
    cosine = np.clip(source @ target, -1., 1.)
    if length < 1e-8:
        return _EYE if cosine >= 0 else Rotation.from_rotvec(np.pi * _perpendicular(source, _UP)).as_matrix()
    return Rotation.from_rotvec(axis * (np.arctan2(length, cosine) / length)).as_matrix()


def _limb_frames(upper_rest, lower_rest, upper, lower, hinge):
    plane = np.cross(upper, lower)
    upper_frame = _frame(upper, plane) @ _frame(upper_rest, hinge).T
    lower_frame = upper_frame @ _between(lower_rest, upper_frame.T @ lower)
    return upper_frame, lower_frame


def _two_bone(origin, target, pole, upper_rest, lower_rest, hinge, max_flex_deg):
    a, b = np.linalg.norm(upper_rest), np.linalg.norm(lower_rest)
    ray = target - origin
    requested_distance = np.linalg.norm(ray)
    direction = ray / requested_distance if requested_distance > 1e-8 else -_UP
    bent_distance = np.sqrt(a*a + b*b + 2*a*b*np.cos(np.deg2rad(max_flex_deg)))
    distance = np.clip(requested_distance, bent_distance, .9995 * (a + b))
    along = (a*a - b*b + distance*distance) / (2 * distance)
    bend = np.sqrt(max(0., a*a - along*along))
    joint = along * direction + bend * _perpendicular(direction, pole)
    return _limb_frames(upper_rest, lower_rest, joint, distance * direction - joint, hinge)


def _leg_frames(origin, target, pole, thigh, shin):
    """Aim the folded chain with its knee constrained to the native X hinge."""
    hinge = -_LATERAL
    along = (thigh @ hinge) * (shin @ hinge)
    cos_term = thigh @ shin - along
    sin_term = thigh @ np.cross(hinge, shin)
    ray = target - origin
    length_sq = ray @ ray
    cos_fold = (length_sq - thigh @ thigh - shin @ shin - 2 * along) / (2 * np.hypot(cos_term, sin_term))
    phase = np.arctan2(sin_term, cos_term)
    flex = np.clip(phase + np.arccos(np.clip(cos_fold, -1., 1.)), np.deg2rad(3.), np.deg2rad(143.))
    knee = Rotation.from_rotvec(flex * hinge).as_matrix()
    folded = thigh + knee @ shin
    ray = ray if length_sq > 1e-12 else -_UP
    hip = _frame(ray, pole) @ _frame(folded, thigh).T
    return hip, knee


def _fk(rest, parents, rotations, root):
    frame = np.empty_like(rotations)
    positions = np.empty_like(rest)
    frame[0], positions[0] = rotations[0], root
    for joint, parent in enumerate(parents, 1):
        frame[joint] = frame[parent] @ rotations[joint]
        positions[joint] = positions[parent] + frame[parent] @ (rest[joint] - rest[parent])
    return frame, positions


def _surface(cad, region, position):
    if region == "ground":
        return np.r_[position[:2], 0.], _UP
    hit = cad.nearest(np.asarray(position, dtype=float).reshape(1, 3), region)
    return hit.closest_m[0], hit.normal[0]


def _region_bounds(cad, surface, regions):
    triangles = cad.triangles[list(regions[surface])]
    return triangles.min((0, 1)), triangles.max((0, 1))


def _hint(observations, segment, default):
    # Without a registered view basis, image directions supply magnitudes.
    values, weights = [], []
    for item in observations:
        confidence = float(item.get("confidence", 1.))
        if item.get("segment") != segment or item.get("visibility") != "visible" or confidence <= 0.:
            continue
        horizontal, vertical = np.abs(item["direction_xy"])
        values.append(np.degrees(np.arctan2(horizontal, vertical)))
        weights.append(confidence)
    return float(np.average(values, weights=weights)) if values else default


def _palm_stand_off(points, offsets, rest, leg_length, tilt, depth_variant):
    """Add space for the elbows when a high contact allows a longer reach."""
    hinge = Rotation.from_rotvec(-np.deg2rad(.76 * max(26., tilt)) * _LATERAL)
    hip_z = np.mean([hinge.apply(rest[hip] - rest[0])[2] for hip, _, _, _ in _LEGS])
    sole_z = np.mean([offsets[f"{side}_sole"][2] for side in _SIDES])
    root_z = .982 * leg_length - hip_z - sole_z + _SEED_GAP_M
    depth = []
    for side, (shoulder, elbow, wrist) in zip(_SIDES, _ARMS, strict=True):
        part = f"{side}_palm"
        if part not in points:
            continue
        shoulder_offset = hinge.apply(rest[shoulder] - rest[0])
        arm_length = np.linalg.norm(rest[elbow] - rest[shoulder]) + np.linalg.norm(rest[wrist] - rest[elbow])
        palm_length = np.linalg.norm(offsets[part])
        vertical = root_z + shoulder_offset[2] - points[part][2] - .25 * palm_length
        preferred = .80 * arm_length
        if abs(vertical) < preferred:
            reach_forward = np.sqrt(preferred ** 2 - vertical ** 2)
            depth.append(shoulder_offset[1] + .9 * palm_length + reach_forward)
    extra = np.mean(depth) - .40 * leg_length if depth else 0.
    maximum = .05 + min(.05, 1.05 * abs(depth_variant))
    return float(np.clip(extra, .05, maximum)) if extra > .015 else 0.


def _seated_back_tilt(cad, back_region, regions, pelvis, low_back, normal, tilt, variant):
    """Use the upper edge of a short back surface to seed a distributed recline."""
    if abs(normal[2]) > .45:
        return tilt
    low, high = _region_bounds(cad, back_region, regions)
    reach_z = pelvis[2] + low_back[2]
    if high[2] >= reach_z - .025:
        return tilt
    radius = np.linalg.norm(low_back[1:])
    target_z = high[2] - min(.016, .12 * (high[2] - low[2])) - pelvis[2]
    if radius <= 1e-8 or abs(target_z) >= radius:
        return tilt
    pitch = np.degrees(np.arctan2(low_back[1], low_back[2]) + np.arccos(target_z / radius))
    weight = .89 + .025 * abs(variant[3])
    return float(np.clip(-pitch * weight, -47., tilt))


def _anchors(cad, active, regions, rest, offsets, variant, observations, seat_clearance=False):
    dx, dy, stance, lean_shift, height_shift = variant
    points, normals = {}, {}
    for part, contact in active.items():
        surface = contact["surface"]
        if surface == "ground":
            continue
        low, high = _region_bounds(cad, surface, regions)
        probe = (low + high) / 2
        span = high - low
        probe[:2] += np.clip([dx, dy], -.33 * span[:2], .33 * span[:2])
        if seat_clearance and part=="pelvis" and "back" not in active:
            # Leave room behind the pelvis for the original chair back.
            probe[1] = min(probe[1]+.16*span[1], high[1]-.20*span[1])
        if part.endswith(("_sole", "_palm")):
            left = part.startswith("left")
            other = f"{'right' if left else 'left'}_{part.split('_')[1]}"
            if other in active and active[other]["surface"] == surface:
                direction = -1 if left else 1
                if part.endswith("_palm"):
                    width = abs(rest[16, 0] - rest[17, 0]) * .46 * stance
                else:
                    width = np.clip(.183 * stance, .176, .201)
                    probe[0] += offsets[part][0]
                    probe[1] += direction * .66 * dy
                probe[0] += direction * min(width, .34 * span[0])
            if part.endswith("_palm") and span[1] > .09:
                probe[1] = low[1] + np.clip(.17 * span[1] + dy, .034, .39 * span[1])
        probe[:2] = np.clip(probe[:2], low[:2], high[:2])
        points[part], normals[part] = _surface(cad, surface, probe)

    palm_points = [points[part] for part in points if part.endswith("_palm")]
    foot_points = [points[part] for part in points if part.endswith("_sole")]
    leg_length = np.mean([np.linalg.norm(rest[knee] - rest[hip]) + np.linalg.norm(rest[ankle] - rest[knee])
                          for hip, knee, ankle, _ in _LEGS])
    palm_on_ground = any(part.endswith("_palm") and row["surface"] == "ground" for part, row in active.items())
    seated = "pelvis" in points
    elevated_stance = len(foot_points) == 2 and min(point[2] for point in foot_points) > .025
    standing_palms = (not seated and "back" not in points and not foot_points and not palm_on_ground
                      and any(active[part]["role"] == "support" and normals[part][2] > .6
                              for part in points if part.endswith("_palm")))
    default_tilt = 31. if palm_points else 39. if palm_on_ground else 33. if elevated_stance else 7.
    tilt = _hint(observations, "torso", default_tilt)
    if palm_points:
        tilt = np.clip(tilt + lean_shift, 22., 47.)
    elif "back" in points:
        tilt = np.clip(-4. + lean_shift, -13., 3.)
    else:
        max_tilt = 47. if palm_on_ground or elevated_stance else 34.
        tilt = np.clip(tilt + lean_shift, 0., max_tilt)
    if seated:
        root = points["pelvis"] + _SEED_GAP_M * normals["pelvis"] - offsets["pelvis"]
        if "back" in points:
            tilt = _seated_back_tilt(cad, active["back"]["surface"], regions, root, offsets["back_lower"],
                                     normals["back"], tilt, variant)
    elif palm_points:
        aim = np.mean(palm_points, axis=0)
        stand_off = 0.
        if standing_palms:
            aim[0] = np.mean([points[f"{side}_palm"][0] - (rest[shoulder, 0] - rest[0, 0])
                             for side, (shoulder, _, _) in zip(_SIDES, _ARMS, strict=True)
                             if f"{side}_palm" in points])
            stand_off = _palm_stand_off(points, offsets, rest, leg_length, tilt, dy)
        root = np.r_[aim[0] + .3 * dx, aim[1] - .40 * leg_length - stand_off + .35 * dy, 0.]
    elif "back" in points:
        root = points["back"] + _SEED_GAP_M * normals["back"] - offsets["back"]
    elif foot_points:
        # A single elevated sole retains room for the other foot on its own side.
        center = np.mean([points[part] - offsets[part] for part in points if part.endswith("_sole")], axis=0)
        if len(foot_points) == 1:
            sole = next(part for part in points if part.endswith("_sole"))
            center[0] -= (-1 if sole.startswith("left") else 1) * .112
        root = center + [dx, dy - (.055 if elevated_stance else .08), 0.]
    else:
        low = cad.vertices.min(axis=0)
        high = cad.vertices.max(axis=0)
        root = np.array([(low[0] + high[0]) * .5 + dx, low[1] - .30 + dy, 0.])

    for side_index, side in enumerate(_SIDES):
        part = f"{side}_sole"
        if part not in points:
            direction = -1 if side == "left" else 1
            if seated:
                width = np.clip(.165 * stance, .150, .189)
                depth = np.clip(.17 + .40 * dy, .15, .22) * leg_length
                offset_xy = offsets[part][:2]
                if seat_clearance:
                    width = np.clip(.125*stance,.108,.155)
            elif standing_palms:
                width = np.clip(.145 * stance, .125, .172)
                depth = .04 * leg_length
                offset_xy = offsets[part][:2]
            else:
                width = max(.115, abs(rest[_LEGS[side_index][0], 0] - rest[0, 0]) + .045) * stance
                depth = .08 * leg_length
                offset_xy = [0., 0.]
            probe = root + [direction * width, depth + direction * .66 * dy, 0.]
            probe[:2] += offset_xy
            if seated and seat_clearance:
                seat_end = _region_bounds(cad,active["pelvis"]["surface"],regions)[1][1]
                probe[1] = max(probe[1],seat_end+.095+.25*dy)
            points[part], normals[part] = _surface(cad, "ground", probe)
        palm = f"{side}_palm"
        if palm in active and palm not in points:
            probe = root + [(-1 if side == "left" else 1) * .19 * stance, .59 * leg_length, 0.]
            points[palm], normals[palm] = _surface(cad, "ground", probe)

    if not seated:
        ankle_guess = [points[f"{side}_sole"] - offsets[f"{side}_sole"] for side in _SIDES]
        thigh = max(_hint(observations, f"{side}_thigh", 0.) for side in _SIDES)
        if palm_on_ground:
            fraction = .49
        elif elevated_stance:
            fraction = .833 - .027 * min(thigh / 90., 1.)
            # The reach fraction applies at the hips, below the pelvis origin.
            height_shift = .22 * height_shift - np.mean([rest[hip, 2] - rest[0, 2] for hip, _, _, _ in _LEGS])
        else:
            fraction = .91 - .19 * min(thigh / 90., 1.)
        root[2] = np.mean([p[2] for p in ankle_guess]) + fraction * leg_length + height_shift
    return root, points, normals, tilt, elevated_stance, standing_palms


def _reachable_root(root, targets, rest, elevated_stance):
    result = root.copy()
    lower, upper = -np.inf, np.inf
    for i, (hip, knee, ankle, _) in enumerate(_LEGS):
        delta = rest[hip] - rest[0]
        thigh, shin = rest[knee] - rest[hip], rest[ankle] - rest[knee]
        reach = .992 * (np.linalg.norm(thigh) + np.linalg.norm(shin))
        lateral = targets[i][:2] - root[:2] - delta[:2]
        base_z = targets[i][2] - delta[2]
        planar_sq = lateral @ lateral
        result[2] = min(result[2], base_z + np.sqrt(max(0., reach*reach - planar_sq)))
        if elevated_stance:
            for angle in (59., 72.):
                folded = thigh + Rotation.from_rotvec(-np.deg2rad(angle) * _LATERAL).apply(shin)
                height = base_z + np.sqrt(max(0., folded @ folded - planar_sq))
                if angle == 59.:
                    upper = min(upper, height)
                else:
                    lower = max(lower, height)
    if elevated_stance and lower <= upper:
        result[2] = np.clip(result[2], lower, upper)
    return result


def _trunk_rotations(count, tilt, pelvis_pitch, shares=(.52, .31, .17)):
    rotations = np.repeat(_EYE[None], count, axis=0)
    rotations[0] = Rotation.from_rotvec(np.deg2rad(pelvis_pitch) * _LATERAL).as_matrix()
    for spine, share in zip((3, 6, 9), shares, strict=True):
        rotations[spine] = Rotation.from_rotvec(-np.deg2rad((tilt + pelvis_pitch) * share) * _LATERAL).as_matrix()
    return rotations


def _standing_root(root, rest, parents, feet, hands, preferred_tilt, variant):
    """Find a common leg and arm reach interval for a sagittal hinge."""
    preferred_flex = np.clip(19. - 90. * variant[4], 14., 26.)
    pitches = np.unique(np.clip(max(26., preferred_tilt) + 8. * np.arange(6), 26., 66.))
    best = None
    for tilt in pitches:
        pelvis_pitch = -min(.76 * tilt, 49.)
        rotations = _trunk_rotations(len(rest), tilt, pelvis_pitch)
        _, relative = _fk(rest, parents, rotations, np.zeros(3))
        desired_z, bottoms, tops = [], [], []
        for (hip, knee, ankle, _), foot in zip(_LEGS, feet, strict=True):
            thigh, shin = rest[knee] - rest[hip], rest[ankle] - rest[knee]
            horizontal = foot[:2] - relative[hip, :2] - root[:2]
            for flex, heights in ((28., bottoms), (12., tops), (preferred_flex, desired_z)):
                folded = thigh + Rotation.from_rotvec(-np.deg2rad(flex) * _LATERAL).apply(shin)
                heights.append(foot[2] - relative[hip, 2] + np.sqrt(max(0., folded @ folded - horizontal @ horizontal)))

        bottom, top = max(bottoms), min(tops)
        height = np.clip(np.mean(desired_z), min(bottom, top), top)
        arm_bottom, arm_top = -np.inf, np.inf
        arm_targets = []
        for side, (shoulder, elbow, wrist) in zip(_SIDES, _ARMS, strict=True):
            if side not in hands:
                continue
            target, _ = hands[side]
            reach = .987 * (np.linalg.norm(rest[elbow] - rest[shoulder]) + np.linalg.norm(rest[wrist] - rest[elbow]))
            displacement = target - relative[shoulder] - np.r_[root[:2], 0.]
            arm_targets.append((displacement, reach))
            horizontal = displacement[:2]
            vertical = np.sqrt(max(0., reach*reach - horizontal @ horizontal))
            center = displacement[2]
            arm_bottom, arm_top = max(arm_bottom, center - vertical), min(arm_top, center + vertical)
        if arm_bottom <= arm_top:
            height = np.clip(height, arm_bottom, arm_top)
        reach_error = max(0., *(np.linalg.norm(delta - height * _UP) - reach for delta, reach in arm_targets))
        leg_error = max(0., bottom - height, height - top)
        rank = (reach_error, leg_error, abs(tilt - preferred_tilt))
        if best is None or rank < best[0]:
            best = (rank, height, tilt, pelvis_pitch)
    _, height, tilt, pitch = best
    return np.r_[root[:2], height], tilt, pitch


def _pose(rest, parents, root, feet, hands, tilt, seated, variant, observations, chair_axes, standing_pitch=0.):
    pelvis_pitch = float(np.clip(14. - .72 * variant[3], 8., 22.)) if seated else standing_pitch
    if seated:
        spans = np.linalg.norm(np.diff(rest[[3, 6, 9, 12]], axis=0), axis=1)
        shares = .5 * spans / spans.sum() + .5 / 3
        rotations = _trunk_rotations(len(rest), tilt, pelvis_pitch, shares)
    else:
        rotations = _trunk_rotations(len(rest), tilt, pelvis_pitch)
    for i, (hip, knee, ankle, _) in enumerate(_LEGS):
        origin = root + rotations[0] @ (rest[hip] - rest[0])
        side = -1. if i == 0 else 1.
        outward = .24 + .65 * abs(variant[1]) if standing_pitch else np.clip(.27 + 1.35 * abs(variant[1]), .27, .39)
        pole = _FORWARD + side * outward * _LATERAL
        hip_frame, knee_frame = _leg_frames(origin, feet[i], pole, rest[knee] - rest[hip], rest[ankle] - rest[knee])
        splay = np.deg2rad(5. + 48. * abs(variant[1]))
        foot_frame = Rotation.from_rotvec(-side * splay * _UP).as_matrix()
        rotations[hip], rotations[knee] = rotations[0].T @ hip_frame, knee_frame
        rotations[ankle] = (hip_frame @ knee_frame).T @ foot_frame
    frames, positions = _fk(rest, parents, rotations, root)
    for i, side in enumerate(_SIDES):
        shoulder, elbow, wrist = _ARMS[i]
        upper_rest, lower_rest = rest[elbow] - rest[shoulder], rest[wrist] - rest[elbow]
        hinge = np.cross(upper_rest, _FORWARD)
        side_sign = -1. if side == "left" else 1.
        if side in hands:
            target, hand_frame = hands[side]
            pole = -_UP + side_sign * .42 * _LATERAL
            upper, lower = _two_bone(positions[shoulder], target, pole, upper_rest, lower_rest, hinge, 146.)
            rotations[wrist] = lower.T @ hand_frame
        else:
            spread = np.deg2rad(np.clip(26. + variant[3] * .33, 22., 31.))
            upper_direction = np.array([side_sign * np.sin(spread), .09, -np.cos(spread)])
            forearm = _hint(observations, f"{side}_forearm", 34.)
            forward = np.clip(.43 + .004 * forearm, .42, .76)
            lower_direction = _unit(upper_direction + forward * _FORWARD)
            upper, lower = _limb_frames(upper_rest, lower_rest, upper_direction, lower_direction, hinge)
        rotations[shoulder] = frames[parents[shoulder - 1]].T @ upper
        rotations[elbow] = upper.T @ lower
    native = chair_axes.T @ rotations @ chair_axes
    q = Rotation.from_matrix(native).as_rotvec().astype(np.float32)
    t = ((root - rest[0]) @ chair_axes).astype(np.float32)
    return q, t


def _samples(body, pose, indices):
    device, dtype = body.template.device, body.template.dtype
    q, t = (torch.as_tensor(value, dtype=dtype, device=device) for value in pose)
    with torch.inference_mode():
        vertices, joints = body(q, t, vertex_indices=torch.as_tensor(indices, dtype=torch.long, device=device))
    return vertices.detach().cpu().numpy(), joints.detach().cpu().numpy()


def _finite_gap(cad, region, points):
    hit = cad.nearest(points, region)
    vector = points - hit.closest_m
    signed = np.einsum("ij,ij->i", vector, hit.normal)
    edge = np.linalg.norm(vector - signed[:, None] * hit.normal, axis=1)
    return signed, edge, hit.normal


def _pelvis_shift(cad, seat, anchor, normal, pelvis, guard, back, regions):
    """Rank a few root translations by support footprint and original-face clearance."""
    center = np.median(pelvis, axis=0)
    base = np.clip(anchor + _SEED_GAP_M * normal - center, [-.09, -.12, -.10], [.09, .12, .10])
    low, high = _region_bounds(cad, seat, regions)
    seat_depth = high[1] - low[1]
    step = min(.045, .15 * seat_depth)
    back_moves = []
    test_back = False
    if back is not None:
        name, points = back
        gap, edge, normals = _finite_gap(cad, name, points + base)
        if np.hypot(gap, edge).min() < .12:
            step = min(.077, .22 * seat_depth)
        eligible = (edge <= .014) & (np.abs(normals[:, 2]) <= .45)
        if np.count_nonzero(eligible) >= min(3, len(points)):
            direction = np.median(normals[eligible], axis=0)
            direction[2] = 0.
            limit = min(.085, .24 * seat_depth)
            shift = np.clip(_SEED_GAP_M - np.median(gap[eligible]), -limit, limit) * direction
            back_moves.extend((base + .5 * shift, base + shift))
            test_back = True
    moves = [base, base + step * _FORWARD, base - step * _FORWARD, *back_moves]

    def measure(move):
        signed, edge, _ = _finite_gap(cad, seat, pelvis + move)
        cost = 2. * max(0., float(edge.max()) - .002)
        cost += float(np.mean(np.abs(signed - _SEED_GAP_M)))
        if cad.closed:
            clearance, _, _ = _finite_gap(cad, None, guard + move)
            depth = np.maximum(-clearance - .001, 0.)
            cost += 2.5 * float(depth.max()) + 4. * float(depth.mean())
        if test_back:
            name, points = back
            hit = cad.nearest(points + move, name)
            cost += .45 * float(np.sort(hit.distance_m)[:min(3, len(points))].mean())
        outside = max(0., float(edge.max()) - .014)
        return outside, cost + .025 * np.linalg.norm(move - base)

    return min(moves, key=measure)


def initial_poses(body, cad, contacts, observations, *, max_starts, seat_clearance=False):
    """Return bounded deterministic SMPL-X native seeds using only the supplied body and CAD.

    Positive support and touch rows define candidate surface aims. The analytical
    solve uses anatomical chain lengths and sparse contact corrections.
    Exact contact, collision and support approval belong to the downstream scorer.
    """
    if isinstance(max_starts, bool) or not isinstance(max_starts, Integral) or max_starts < 0:
        raise ValueError("max_starts must be a nonnegative integer")
    if not max_starts:
        return []
    active = {}
    lift = {}
    regions = cad.regions
    for row in sorted(contacts, key=lambda row: (row["role"] != "support", row["surface"], row["body_part"])):
        part, surface, role = row["body_part"], row["surface"], row["role"]
        if part not in _PARTS:
            continue
        if role == "clearance" and part.endswith("_sole") and surface == "ground":
            lift[part] = max(lift.get(part, 0.), float(row.get("min_gap_m", .01)) + .025)
        if role not in {"support", "touch"} or part in active:
            continue
        if surface != "ground" and surface not in regions:
            raise ValueError(f"Unknown contact surface {surface!r}")
        ids = np.asarray(row["samples"])
        if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or ids.min() < 0
                or ids.max() >= len(body.template)):
            raise ValueError(f"Invalid sparse contact samples for {part!r}")
        active[part] = row

    axes = body.model_to_chair.detach().cpu().numpy().astype(float)
    rest = body.rest_joints.detach().cpu().numpy().astype(float) @ axes.T
    template = body.template.detach().cpu().numpy()
    parts = {name: np.asarray(row["samples"], dtype=int) for name, row in active.items()}
    if "pelvis" in active and active["pelvis"]["surface"] != "ground":
        labels = body.weights.detach().cpu().numpy().argmax(axis=1)
        guards = [parts["pelvis"]]
        for label in (0, 1, 2, 3):
            ids = np.flatnonzero(labels == label)
            if len(ids):
                ordered = ids[np.argsort(template[ids] @ axes[1], kind="stable")]
                guards.append(ordered[np.linspace(0, len(ordered) - 1, min(16, len(ordered)), dtype=int)])
        parts["seat_guard"] = np.unique(np.concatenate(guards))
    for side, (_, _, ankle, toe) in zip(_SIDES, _LEGS, strict=True):
        part = f"{side}_sole"
        if part not in parts:
            # Choose a few low rest vertices attached to this foot for an implicit ground anchor.
            weights = body.weights.detach().cpu().numpy()[:, [ankle, toe]].sum(axis=1)
            eligible = np.flatnonzero(weights > .60)
            if len(eligible):
                heights = template[eligible] @ axes[2]
                parts[part] = eligible[np.argsort(heights, kind="stable")[:8]]
    sample_ids = np.unique(np.concatenate(tuple(parts.values()))) if parts else np.empty(0, dtype=int)
    selections = {name: np.searchsorted(sample_ids, ids) for name, ids in parts.items()}
    offsets = {}
    controls = {"pelvis": 0, "back": 0}
    for i, side in enumerate(_SIDES):
        controls[f"{side}_sole"] = _LEGS[i][2]
        controls[f"{side}_palm"] = _ARMS[i][2]
    for part, joint in controls.items():
        if part in parts:
            offsets[part] = np.median(template[parts[part]] @ axes.T, axis=0) - rest[joint]
        elif part.endswith("_sole"):
            offsets[part] = .075 * _FORWARD - .072 * _UP
    if "back" in parts:
        rest_back = template[parts["back"]] @ axes.T
        near = rest_back[np.argsort(rest_back[:, 2], kind="stable")[:max(3, len(rest_back) // 4)]]
        offsets["back_lower"] = np.median(near, axis=0) - rest[0]

    output = []
    observations = tuple(observations)
    for variant in _VARIANTS[:max_starts]:
        root, anchors, normals, preferred_tilt, elevated_stance, standing_palms = _anchors(
            cad, active, regions, rest, offsets, variant, observations, seat_clearance
        )
        tilt, pitch = preferred_tilt, 0.
        foot_points = []
        for side in _SIDES:
            part = f"{side}_sole"
            lift_height = 0. if part in active else lift.get(part, 0.)
            foot_points.append(anchors[part] + (_SEED_GAP_M + lift_height) * normals[part])
        feet = [point - offsets[f"{side}_sole"] for point, side in zip(foot_points, _SIDES, strict=True)]
        hands = {}
        for side in _SIDES:
            part = f"{side}_palm"
            if part in anchors:
                normal = normals[part]
                # Keep a forward, slightly descending wrist-to-palm lever for a top support.
                tangent = _perpendicular(normal, _FORWARD)
                hand_offset = _unit(tangent - .4 * normal) * max(.018, np.linalg.norm(offsets[part]))
                rest_offset = offsets[part] if np.linalg.norm(offsets[part]) > 1e-8 else _LATERAL
                frame = _between(rest_offset, hand_offset)
                hands[side] = (anchors[part] + _SEED_GAP_M * normal - frame @ offsets[part], frame)
        seated = "pelvis" in anchors
        if standing_palms and not lift:
            root, tilt, pitch = _standing_root(root, rest, body.parents, feet, hands, preferred_tilt, variant)
        elif not seated:
            root = _reachable_root(root, feet, rest, elevated_stance)
        pose = _pose(rest, body.parents, root, feet, hands, tilt, seated, variant, observations, axes, pitch)
        if len(sample_ids):
            vertices, joints = _samples(body, pose, sample_ids)
            centers = {name: np.median(vertices[indices], axis=0) for name, indices in selections.items()}
            if seated:
                back = ((active["back"]["surface"], vertices[selections["back"]]) if "back" in anchors else None)
                root += _pelvis_shift(cad, active["pelvis"]["surface"], anchors["pelvis"], normals["pelvis"],
                                      vertices[selections["pelvis"]], vertices[selections["seat_guard"]], back, regions)
            elif "back" in anchors:
                normal_xy = normals["back"].copy()
                normal_xy[2] = 0.
                delta = (anchors["back"] + _SEED_GAP_M * normals["back"] - centers["back"]) @ normal_xy
                root += np.clip(delta, -.05, .05) * normal_xy
            for i, side in enumerate(_SIDES):
                foot, palm = f"{side}_sole", f"{side}_palm"
                if foot in centers:
                    normal = normals[foot]
                    relative = (vertices[selections[foot]] - centers[foot]) @ normal
                    aim_height = (foot_points[i] - anchors[foot]) @ normal
                    padding = max(0., .001 - aim_height - float(relative.min()))
                    feet[i] = foot_points[i] + padding * normal - (centers[foot] - joints[_LEGS[i][2]])
                if side in hands:
                    target = anchors[palm] + _SEED_GAP_M * normals[palm]
                    hands[side] = (target - (centers[palm] - joints[_ARMS[i][2]]), hands[side][1])
            if standing_palms and not lift:
                root, tilt, pitch = _standing_root(root, rest, body.parents, feet, hands, preferred_tilt, variant)
            elif not seated:
                root = _reachable_root(root, feet, rest, elevated_stance)
            pose = _pose(rest, body.parents, root, feet, hands, tilt, seated, variant, observations, axes, pitch)
            if seated and normals["pelvis"][2] > .65:
                # Recomputed hip flexion can raise the posterior patch after the first correction.
                vertices, _ = _samples(body, pose, parts["pelvis"])
                normal = normals["pelvis"]
                gaps, edge, _ = _finite_gap(cad, active["pelvis"]["surface"], vertices)
                if np.all(edge < .012):
                    trim = np.clip(_SEED_GAP_M - float(gaps.min()), -.028, .022)
                    root += trim * normal
                    pose = _pose(rest, body.parents, root, feet, hands, tilt, seated, variant, observations, axes)
        output.append(pose)
    return output
