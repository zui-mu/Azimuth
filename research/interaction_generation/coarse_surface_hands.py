"""Surface-normal palm touch with an elbow pole inherited from the coarse pose."""
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from .acceptance import CONTACT_GAP_M, GROUND_HEIGHT_M, joint_prior
from .body import _finite_float32
from .geometry import SURFACE_EPS_M
from .hand_seed import (
    _apply_arm, _between, _direction, _hand_template, _tangent, _world_rotations, solve_two_bone,
)
from .solver_core import SparseSkin, separating_directions
from .thigh_contact import THIGH_SURFACES, THIGH_TOUCH_GAP_M


_PALMS = ("left_palm", "right_palm")
_ARM = ((16, 18, 20), (17, 19, 21))
_CLEARANCE_M = .003
_YAW_DEG = (0., -25., 25., -45., 45.)
_TILT_DEG = ((0., 0.), (-8., 0.), (0., 10.), (0., -10.))
_POLE_DEG = (0., -20., 20., -35., 35., -50., 50., -65., 65.)
_LEGS = (1, 2, 4, 5, 7, 8, 10, 11)
_MICRO_LIMIT = np.deg2rad(3.)


def _decode(body, q, t):
    with torch.inference_mode():
        vertices, joints = body(torch.from_numpy(q), torch.from_numpy(t))
    return vertices.numpy(), joints.numpy()


def _coarse_pole(joints, coarse_frame, base_frame):
    shoulder, elbow, wrist = joints
    ray = _direction(wrist - shoulder, -coarse_frame[:, 1])
    radial = _tangent(elbow - shoulder, ray)
    pole = _direction(radial, -coarse_frame[:, 1])
    return base_frame @ (coarse_frame.T @ pole)


def _touch_edges(contacts):
    edges = {}
    for edge in contacts:
        part = edge["body_part"]
        if part not in _PALMS:
            continue
        if edge["role"] == "support":
            edges[part] = None
        elif edge["role"] == "touch":
            edges[part] = edge if part not in edges else None
    return [edges[part] for part in _PALMS if edges.get(part) is not None]


def _surface_query(verifier, cad, mesh, name, points):
    if name in THIGH_SURFACES:
        hit = verifier.thigh_atlas.nearest(mesh, name, points)
        return hit.closest_m, hit.normal, hit.distance_m, hit.footprint
    if name == "ground":
        closest = points.copy()
        closest[:, 2] = GROUND_HEIGHT_M
        normals = np.broadcast_to([0., 0., 1.], points.shape)
        return closest, normals, np.abs(points[:, 2] - GROUND_HEIGHT_M), np.ones(len(points), bool)
    hit = cad.nearest(points, name)
    return hit.closest_m, hit.normal, hit.distance_m, np.ones(len(points), bool)


def _landing_sites(edge, verifier, cad, mesh, joints, coarse_center, transported_center, frame):
    name = edge["surface"]
    right, forward, up = -frame[:, 0], frame[:, 2], frame[:, 1]
    if "target_xyz_m" in edge:
        queries = [edge["target_xyz_m"]]
    elif name in THIGH_SURFACES:
        side = int(name == "right_thigh")
        hip, knee = joints[[1 + side, 4 + side]]
        queries = [transported_center, coarse_center]
        queries.extend(hip + fraction * (knee - hip) + .15 * up + offset * right
                       for fraction, offset in product((.60, .76, .88), (0., -.035, .035)))
    else:
        queries = [transported_center, coarse_center]
        queries.extend(coarse_center + depth * forward + offset * right
                       for depth, offset in product((-.08, 0., .08, .16), (0., -.025, .025)))
    centers, normals, _, _ = _surface_query(verifier, cad, mesh, name, np.asarray(queries))
    unique = []
    for center, normal in zip(centers, normals, strict=True):
        if all(np.linalg.norm(center - previous) > .006 for previous, _ in unique):
            unique.append((center, normal))
    return unique


def _palm_rotation(hand, forward, normal, yaw, pitch, roll):
    forward = Rotation.from_rotvec(np.deg2rad(yaw) * normal).apply(forward)
    lateral = np.cross(-normal, forward)
    basis = np.column_stack((forward, lateral, -normal))
    tilt = Rotation.from_rotvec(np.deg2rad(pitch * lateral + roll * forward))
    return tilt.as_matrix() @ basis @ hand.basis.T


def _arm_options(body, verifier, cad, edge, base_q, t, coarse_q, base, coarse):
    side = _PALMS.index(edge["body_part"])
    arm = _ARM[side]
    shoulder, elbow, wrist = arm
    mesh, joints, world = base
    coarse_mesh, coarse_joints, coarse_world = coarse
    frame = world[9]
    transport = frame @ coarse_world[9].T
    rest = body.rest_joints.numpy().astype(float)
    rigid = _hand_template(body, rest, side, edge["samples"])
    skin = SparseSkin(body, rigid.indices)
    anchor = joints[shoulder]
    pole = _coarse_pole(coarse_joints[list(arm)], coarse_world[9], frame)
    coarse_direction = transport @ _direction(coarse_joints[elbow] - coarse_joints[shoulder], pole)
    digit_direction = transport @ coarse_world[wrist] @ rigid.basis[:, 0]
    coarse_center = coarse_mesh[edge["samples"]].mean(axis=0)
    transported_center = anchor + transport @ (coarse_center - coarse_joints[shoulder])
    landings = _landing_sites(edge, verifier, cad, mesh, joints, coarse_center, transported_center, frame)
    parent = world[body.parents[shoulder - 1]]
    fingers = slice(25 + 15 * side, 40 + 15 * side)
    seed = base_q.copy()
    seed[list(arm)] = coarse_q[list(arm)]
    seed[fingers] = rigid.finger_rotvecs
    proposals = []
    for center, normal in landings:
        forward = _direction(_tangent(frame[:, 2], normal), frame[:, 0])
        coarse_forward = _direction(_tangent(digit_direction, normal), forward)
        forward = _direction(.65 * coarse_forward + .35 * forward, forward)
        for yaw, (pitch, roll), swivel in product(_YAW_DEG, _TILT_DEG, _POLE_DEG):
            rotation = _palm_rotation(rigid, forward, normal, yaw, pitch, roll)
            target = center + _CLEARANCE_M * normal - rotation @ rigid.centroid_from_wrist
            reach = _direction(target - anchor, -frame[:, 1])
            rotated_pole = Rotation.from_rotvec(np.deg2rad(swivel) * reach).apply(pole)
            q = seed.copy()
            _apply_arm(q, arm, parent, rest, anchor, target, rotated_pole, rotation, False)
            proposals.append((q, center, normal, (yaw, pitch, roll, swivel), rotation, target, rotated_pole))

    name = edge["surface"]
    is_thigh = name in THIGH_SURFACES
    max_gap = float(edge.get("max_gap_m", CONTACT_GAP_M))
    if is_thigh:
        max_gap = min(max_gap, THIGH_TOUCH_GAP_M)
    scored = []
    for start in range(0, len(proposals), 64):
        options = proposals[start:start + 64]
        poses = np.stack([item[0] for item in options])
        translations = np.broadcast_to(t, (len(options), 3))
        vertices, _ = skin.evaluate(poses, translations)
        for i, (q, center, normal, angles, rotation, target, rotated_pole) in enumerate(options):
            # Correct the analytic wrist translation for pad shape and SMPL-X pose blend shapes.
            offsets = (vertices[i, rigid.pads] - center) @ normal
            correction = np.clip(_CLEARANCE_M - np.quantile(offsets, .12), -.018, .030)
            _apply_arm(q, arm, parent, rest, anchor, target + correction * normal, rotated_pole, rotation, False)
            poses[i] = q
        vertices, joints_batch = skin.evaluate(poses, translations)
        for points, posed_joints, (q, center, normal, angles, *_) in zip(vertices, joints_batch, options, strict=True):
            if joint_prior(q)["status"] != "pass":
                continue
            closest, normals, distances, footprint = _surface_query(verifier, cad, mesh, name, points)
            signed = np.einsum("ij,ij->i", points - closest, normals)
            pads = rigid.pads
            close = (signed[pads] >= 0.) & (distances[pads] <= max_gap) & footprint[pads]
            if not close.any():
                continue
            if is_thigh:
                behind = -signed[rigid.clearance][footprint[rigid.clearance]]
                penetration = max(0., behind.max(initial=0.))
                if penetration > .004:
                    continue
            else:
                penetration = 0.
            cad_hit = cad.nearest(points)
            cad_signed = np.einsum("ij,ij->i", points - cad_hit.closest_m, cad_hit.normal)
            cad_penetration = max(0., -cad_signed.min())
            upper = _direction(posed_joints[elbow] - posed_joints[shoulder], coarse_direction)
            lower = _direction(posed_joints[wrist] - posed_joints[elbow], digit_direction)
            deviation = np.arccos(np.clip(upper @ coarse_direction, -1., 1.))
            outward = frame[:, 0] * (1. if side == 0 else -1.)
            abduction = np.arcsin(np.clip(upper @ outward, -1., 1.))
            # Nearly tucked arms can overlap the fixed upper torso. The
            # exact verifier still decides whether this clearance is needed.
            axilla = max(0., np.deg2rad(27.) - abduction)
            wrist_bend = np.arccos(np.clip(lower @ Rotation.from_rotvec(
                np.deg2rad(angles[0]) * normal).apply(_direction(_tangent(digit_direction, normal), lower)),
                -1., 1.))
            merit = (deviation + .25 * wrist_bend + .004 * abs(angles[3]) + 2.5 * axilla
                     + 90. * penetration + 85. * cad_penetration
                     + 1.2 * np.linalg.norm(center - coarse_center)
                     - .002 * min(int(close.sum()), 35))
            metadata = dict(body_part=edge["body_part"], surface=name, surface_point_m=center.tolist(),
                            outward_normal=normal.tolist(), offset_mm=1000. * _CLEARANCE_M,
                            upper_direction_delta_deg=float(np.rad2deg(deviation)),
                            elbow_abduction_deg=float(np.rad2deg(abduction)), swivel_deg=angles[3])
            scored.append((float(merit), q, metadata))
    return sorted(scored, key=lambda option: option[0])


def _shoulder_twists(q, side, rest):
    """Change shoulder roll while keeping elbow, wrist and hand transforms."""
    shoulder, elbow, _ = _ARM[side]
    axis = _direction(rest[elbow] - rest[shoulder], np.eye(3)[0])
    upper, forearm = Rotation.from_rotvec(q[[shoulder, elbow]])
    for angle in (0., -26., 26., -52., 52.):
        twist = Rotation.from_rotvec(np.deg2rad(angle) * axis)
        trial = q.copy()
        trial[[shoulder, elbow]] = (upper * twist).as_rotvec(), (twist.inv() * forearm).as_rotvec()
        yield angle, trial


def _arm_twist(q, side, rest, upper_deg, forearm_deg):
    arm = list(_ARM[side])
    axes = np.diff(rest[arm], axis=0)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    upper, lower, wrist = Rotation.from_rotvec(q[arm])
    shoulder_roll, elbow_roll = Rotation.from_rotvec(
        axes * np.deg2rad([upper_deg, forearm_deg])[:, None])
    trial = q.copy()
    trial[arm] = ((upper * shoulder_roll).as_rotvec(),
                  (shoulder_roll.inv() * lower * elbow_roll).as_rotvec(),
                  (elbow_roll.inv() * wrist).as_rotvec())
    return trial


def _screen_options(options, side, rest):
    """Spread exact probes across distinct wrist landings and elbow swivels."""
    groups = {}
    for option in options:
        metadata = option[2]
        site = tuple(metadata["surface_point_m"]), metadata["swivel_deg"]
        if site not in groups:
            groups[site] = option
    diverse = list(groups.values())[:12]
    for rank, (merit, q, metadata) in enumerate(diverse):
        for twist, trial in _shoulder_twists(q, side, rest):
            if rank >= 8 and abs(twist) > 26.:
                continue
            yield merit + .0015 * abs(twist), trial, dict(metadata, shoulder_twist_deg=twist)


def _micro_step(body, q, t, report, base_q):
    """Repair low-body witnesses inside a foundation-relative geodesic ball."""
    if (report["cad"]["status"] != "pass"
            or any(report["checks"][check] != "pass" for check in ("contacts", "support", "naturalness"))):
        return None
    self_report = report["self_intersection"]
    pairs = np.asarray(self_report["new_pairs"], dtype=int).reshape(-1, 2)
    labels = np.asarray(self_report.get("new_label_pairs", []), dtype=int)
    if len(pairs):
        pairs = pairs[np.isin(labels, _LEGS).all(axis=1)]
    if len(pairs) > 20:
        return None
    if not len(pairs) and report["ground_min_mm"] >= -1000 * SURFACE_EPS_M:
        return None
    vertices, _ = _decode(body, q, t)
    feet = np.flatnonzero(vertices[:, 2] < .012)
    faces = body.faces[pairs]
    vertices_needed = np.unique(np.r_[feet, faces.ravel()])
    skin = SparseSkin(body, vertices_needed)
    ground = np.searchsorted(vertices_needed, feet)
    slots = np.searchsorted(vertices_needed, faces)
    axes = separating_directions(vertices[faces]) if len(pairs) else np.empty((0, 3))
    leg_ids = list(_LEGS)
    base_rotation = Rotation.from_rotvec(base_q[leg_ids])
    trial = q.copy()

    def apply(delta):
        delta = delta.reshape(-1, 3)
        radius = np.linalg.norm(delta, axis=1, keepdims=True)
        delta = delta * np.minimum(1., _MICRO_LIMIT / np.maximum(radius, 1e-12))
        trial[leg_ids] = (base_rotation * Rotation.from_rotvec(delta)).as_rotvec()

    def residual(delta):
        apply(delta)
        local, _ = skin.evaluate(trial[None], t[None])
        local = local[0]
        triangles = local[slots]
        projected = np.einsum("ijkl,il->ijk", triangles, axes)
        gaps = projected[:, 1].min(axis=1) - projected[:, 0].max(axis=1)
        return np.r_[np.maximum(.0003 - local[ground, 2], 0.) * 1000.,
                     np.maximum(.00004 - gaps, 0.) * 1000., .15 * delta]

    fit = least_squares(residual, np.zeros(3 * len(leg_ids)), max_nfev=20, diff_step=.01)
    apply(fit.x)
    return trial


def _supported(report):
    return (report["support"]["status"] == "pass"
            and report["ground_min_mm"] >= -1000. * SURFACE_EPS_M
            and all(row["status"] == "pass" for row in report["contacts"] if row["role"] == "support"))


def _certificate_rank(report, merit):
    cad = report["cad"]
    pairs = report["self_intersection"]["new_pair_count"]
    return (cad["status"] != "pass", cad["surface_pair_count"] + cad["inside_body_vertices"]
            + cad["inside_cad_vertices"], report["checks"]["naturalness"] != "pass",
            sum(row["status"] != "pass" for row in report["contacts"]),
            pairs if pairs is not None else float("inf"), merit)


def _collar_retarget(q, side, delta, joints, world, rest, parents):
    """Adjust the collar, then reaim the arm at its wrist with the same pole."""
    collar = 13 + side
    shoulder_id, elbow_id, wrist_id = _ARM[side]
    shoulder, elbow, wrist = joints[[shoulder_id, elbow_id, wrist_id]]
    local = Rotation.from_rotvec(q[collar]) * Rotation.from_rotvec(delta)
    parent = world[parents[collar - 1]] @ local.as_matrix()
    center = joints[collar] + parent @ (rest[shoulder_id] - rest[collar])
    upper, lower = elbow - shoulder, wrist - elbow
    lengths = np.linalg.norm([upper, lower], axis=1)
    elbow_target, wrist_target = solve_two_bone(center, wrist, *lengths, upper)
    upper_world = _between(upper, elbow_target - center) @ world[shoulder_id]
    lower_world = _between(lower, wrist_target - elbow_target) @ world[elbow_id]
    trial = q.copy()
    trial[collar] = local.as_rotvec()
    trial[[shoulder_id, elbow_id, wrist_id]] = Rotation.from_matrix(np.stack((
        parent.T @ upper_world, upper_world.T @ lower_world, lower_world.T @ world[wrist_id],
    ))).as_rotvec()
    return trial


def _collar_proposals(body, q, t, report, base_q, sides):
    self_report = report["self_intersection"]
    pairs = np.asarray(self_report["new_pairs"], dtype=int).reshape(-1, 2)
    labels = np.asarray(self_report["new_label_pairs"], dtype=int).reshape(-1, 2)
    upper_ids = {side: (13 + side, *_ARM[side]) for side in sides}
    affected = np.isin(labels, [joint for ids in upper_ids.values() for joint in ids]).any(axis=1)
    if not 0 < affected.sum() <= 20:
        return []
    vertices, joints = _decode(body, q, t)
    world = _world_rotations(body, q)
    rest = body.rest_joints.numpy()
    directions = np.asarray(list(product((-1., 0., 1.), repeat=3)))
    directions = directions[np.any(directions, axis=1)]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    deltas = np.vstack((np.deg2rad(1.5) * directions, np.deg2rad(2.999) * directions))
    options = []
    for side, ids in upper_ids.items():
        if not np.isin(labels, ids).any():
            continue
        collar = 13 + side
        foundation = Rotation.from_rotvec(base_q[collar])
        for delta in deltas:
            aimed = _collar_retarget(q, side, delta, joints, world, rest, body.parents)
            drift = (foundation.inv() * Rotation.from_rotvec(aimed[collar])).magnitude()
            if drift > _MICRO_LIMIT:
                continue
            for upper, lower in ((0., 0.), (-12., 0.), (12., 0.), (0., -12.), (0., 12.)):
                pose = _arm_twist(aimed, side, rest, upper, lower)
                if joint_prior(pose)["status"] == "pass":
                    info = dict(body_part=_PALMS[side], collar_drift_deg=float(np.rad2deg(drift)),
                                shoulder_twist_deg=upper, forearm_twist_deg=lower)
                    options.append((pose, info))
    if not options:
        return []
    faces = body.faces[pairs[affected]]
    ids = np.unique(faces)
    axes = separating_directions(vertices[faces])
    skin = SparseSkin(body, ids)
    poses = np.stack([pose for pose, _ in options])
    points, _ = skin.evaluate(poses, np.broadcast_to(t, (len(poses), 3)))
    triangles = points[:, np.searchsorted(ids, faces)]
    projection = np.einsum("nijkl,il->nijk", triangles, axes)
    gaps = projection[:, :, 1].min(-1) - projection[:, :, 0].max(-1)
    merit = ((gaps <= SURFACE_EPS_M) + 200. * np.maximum(-gaps, 0.)).sum(1)
    return [options[i] for i in np.argsort(merit, kind="stable")[:12]]


def _repair_shoulders(body, verifier, cad, contacts, q, t, report, base_q, sides):
    """Use exact fold witnesses to select a bounded collar and arm-roll adjustment."""
    history = []
    if report["cad"]["status"] != "pass" or report["checks"]["contacts"] != "pass":
        return q, report, history
    for _ in range(3):
        best = None
        for trial, info in _collar_proposals(body, q, t, report, base_q, sides):
            check = verifier.evaluate(trial, t, cad, contacts)
            micro = _micro_step(body, trial, t, check, base_q)
            if micro is not None:
                corrected = verifier.evaluate(micro, t, cad, contacts)
                if _supported(corrected) and (not _supported(check)
                        or _certificate_rank(corrected, 0.) <= _certificate_rank(check, 0.)):
                    trial, check = micro, corrected
            if check["status"] == "pass":
                return trial, check, history + [info]
            rank = _certificate_rank(check, 0.)
            if (_supported(check) and rank < _certificate_rank(report, 0.)
                    and (best is None or rank < best[0])):
                best = rank, trial, check, info
        if best is None:
            break
        _, q, report, info = best
        history.append(info)
    return q, report, history


def candidates(body, verifier, cad, contacts, base_q, t, coarse_q, *, include_rejected=False):
    """Yield native pose/metadata pairs passing the full independent verifier.

    The caller supplies a support foundation and the input coarse pose. Only
    touch arms and their fingers are eligible for IK. Root translation stays
    at the supplied native translation. Optional leg corrections stay within
    three degrees of the foundation at each joint, as do collar adjustments.
    With include_rejected,
    if no pose passes, yield up to two ranked support-valid, fully evaluated
    poses for active-pair repair. Read metadata["certificate"] for status.
    """
    edges = _touch_edges(contacts)
    if not edges or any(edge["surface"] in THIGH_SURFACES and verifier.thigh_atlas is None for edge in edges):
        return
    base_q = _finite_float32(base_q, "foundation pose", (55, 3))
    coarse_q = _finite_float32(coarse_q, "coarse pose", (55, 3))
    t = _finite_float32(t, "translation", (3,))
    base = (*_decode(body, base_q, t), _world_rotations(body, base_q))
    coarse = (*_decode(body, coarse_q, t), _world_rotations(body, coarse_q))
    plans = [_arm_options(body, verifier, cad, edge, base_q, t, coarse_q, base, coarse) for edge in edges]
    if not all(plans):
        return
    touch_ids = {id(edge) for edge in edges}
    support = [edge for edge in contacts if id(edge) not in touch_ids]
    arms = []
    rest = body.rest_joints.numpy()
    for edge, options in zip(edges, plans, strict=True):
        checked = []
        rejected = []
        for merit, q, info in _screen_options(options, _PALMS.index(edge["body_part"]), rest):
            partial = verifier.evaluate(q, t, cad, support + [edge], repair_witnesses=True)
            # The final bilateral pose is repaired against its own witnesses.
            lower_only = (partial["cad"]["status"] == "pass"
                          and all(partial["checks"][key] == "pass" for key in ("contacts", "support", "naturalness"))
                          and all(np.isin(labels, _LEGS).all()
                                  for labels in partial["self_intersection"].get("new_label_pairs", [])))
            if partial["status"] == "pass" or lower_only:
                checked.append((merit, q, info))
                if len(checked) == 4:
                    break
            elif partial["support"]["status"] == "pass":
                rejected.append((_certificate_rank(partial, merit), (merit, q, info)))
        if len(checked) < 4:
            checked.extend(item for _, item in sorted(rejected, key=lambda row: row[0])[:4 - len(checked)])
        if not checked:
            return
        arms.append(checked)
    fallback = []
    passed = False
    for options in sorted(product(*arms), key=lambda combo: sum(item[0] for item in combo)):
        q = base_q.copy()
        for _, pose, info in options:
            side = _PALMS.index(info["body_part"])
            slots = [*_ARM[side], *range(25 + 15 * side, 40 + 15 * side)]
            q[slots] = pose[slots]
        report = verifier.evaluate(q, t, cad, contacts)
        if report["status"] != "pass":
            micro = _micro_step(body, q, t, report, base_q)
            if micro is not None:
                modified = verifier.evaluate(micro, t, cad, contacts)
                if (modified["status"] == "pass" or
                        (_supported(modified)
                         and (not _supported(report) or _certificate_rank(modified, 0.) < _certificate_rank(report, 0.)))):
                    q, report = micro, modified
        metadata = dict(route="coarse_surface_hands", hands=[item[2] for item in options], certificate=report)
        if report["status"] == "pass":
            passed = True
            yield q, metadata
        elif _supported(report):
            merit = sum(item[0] for item in options)
            fallback.append((_certificate_rank(report, merit), q, metadata, merit))
    if passed:
        return
    finalists = sorted(fallback, key=lambda item: item[0])[:2]
    sides = [_PALMS.index(edge["body_part"]) for edge in edges]
    repaired = []
    for _, q, metadata, merit in finalists:
        q, report, cleanup = _repair_shoulders(
            body, verifier, cad, contacts, q, t, metadata["certificate"], base_q, sides)
        metadata = dict(metadata, certificate=report, shoulder_cleanup=cleanup)
        if report["status"] == "pass":
            yield q, metadata
            return
        repaired.append((_certificate_rank(report, merit), q, metadata))
    if include_rejected:
        for _, q, metadata in sorted(repaired, key=lambda item: item[0]):
            yield q, metadata
