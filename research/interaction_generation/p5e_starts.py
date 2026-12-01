"""Deterministic lower-body splice and bounded geometry-only seed curation."""

import numpy as np
from scipy.spatial.transform import Rotation

from .boundary_funnel import analyze, decode
from .geometry import SURFACE_EPS_M
from .hand_seed import dress_hands
from .p4_escape import cad_violation
from .p5d_seed_cleanup import clean_template
from .seeds import initial_poses


LOWER_JOINTS = (0, 1, 2, 4, 5, 7, 8, 10, 11)
ARM_LINKS = ((16, 18), (18, 20), (17, 19), (19, 21))
TORSO_LIMIT_DEG = 5.
ARM_LIMIT_DEG = 25.


def hybrid_pose(raw, analytic):
    q, _ = raw
    lower, t = analytic
    mixed = q.copy()
    mixed[list(LOWER_JOINTS)] = lower[list(LOWER_JOINTS)]
    # Encode the old torso orientation in the new pelvis frame.
    mixed[3] = (Rotation.from_rotvec(lower[0]).inv()*Rotation.from_rotvec(q[0])*
                Rotation.from_rotvec(q[3])).as_rotvec()
    return mixed, t.copy()


def preservation(reference_joints, joints):
    links = np.array(((0, 12), *ARM_LINKS))
    a, b = (p[links[:, 1]]-p[links[:, 0]] for p in (reference_joints, joints))
    cosines = (a*b).sum(axis=1)/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1.e-12)
    angles = np.rad2deg(np.arccos(np.clip(cosines, -1., 1.)))
    return dict(torso_deg=float(angles[0]), arm_segments_deg=angles[1:].tolist(),
                accepted=bool(angles[0] <= TORSO_LIMIT_DEG and max(angles[1:]) <= ARM_LIMIT_DEG))


def pose_edit(body, raw, candidate):
    q, t = candidate
    rq, rt = raw
    changes = (Rotation.from_rotvec(rq).inv()*Rotation.from_rotvec(q)).magnitude()
    _, rj = decode(body, *raw)
    _, cj = decode(body, *candidate)
    delta = t.astype(float)-rt
    return dict(joints=[dict(index=i, delta_native_axis_angle_rad=(q[i]-rq[i]).tolist(),
                             delta_so3_deg=float(np.rad2deg(changes[i])))
                        for i in np.flatnonzero(np.any(q != rq, axis=1))],
                translation_native_m=delta.tolist(),
                translation_furniture_m=(body.model_to_chair.numpy()@delta).tolist(),
                pelvis_furniture_m=(cj[0]-rj[0]).tolist(), **preservation(rj.astype(float), cj.astype(float)))


def _support_shift(body, cad, pose, contacts):
    vertices, _ = decode(body, *pose)
    gaps = []
    for edge in contacts:
        if edge['role'] != 'support':
            continue
        points = vertices[edge['samples']]
        surface = edge['surface']
        if surface == 'ground':
            gaps.append(np.array([0., 0., .002 - np.quantile(points[:, 2], .12)]))
        elif surface in cad.regions:
            hit = cad.nearest(points, surface)
            gaps.append(np.median(hit.closest_m+.002*hit.normal-points, axis=0))
    move = np.clip(np.median(gaps, axis=0), [-.07, -.10, -.10], [.07, .10, .10]) if gaps else np.zeros(3)
    move[2] = max(move[2], min(.10, .001-float(vertices[:, 2].min())))
    q, t = pose
    return q, (t+move@body.model_to_chair.numpy()).astype(np.float32)


def _palm_aim(body, cad, pose, contacts, axes, observations):
    q, t = pose
    vertices, _ = decode(body, q, t)
    edges = []
    for edge in contacts:
        if edge['body_part'].endswith('_palm') and edge['surface'] in cad.regions and edge['role'] in ('support', 'touch'):
            hit = cad.nearest(vertices[edge['samples']].mean(axis=0, keepdims=True), edge['surface'])
            edges.append(dict(edge, target_xyz_m=hit.closest_m[0]))
    if not edges:
        return ()
    aim = dress_hands(body, cad, edges, dict(view_axes=axes, pose_observations=observations), q, t)
    active = [i for i in np.flatnonzero(np.any(aim != q, axis=1)) if i in (16, 17, 18, 19, 20, 21)]
    variants = []
    for fraction in (.5, 1.):
        pose_q = q.copy()
        if active:
            before = Rotation.from_rotvec(q[active])
            change = (before.inv()*Rotation.from_rotvec(aim[active])).as_rotvec()
            pose_q[active] = (before*Rotation.from_rotvec(fraction*change)).as_rotvec()
        variants.append((f'declared_palm_ik_{fraction:g}', (pose_q, t)))
    return variants


def starting_poses(body, verifier, cad, spec, raw, graph, decision, observations, axes, *, category_check=None):
    """Geometry ranks candidates; sealed intent readings are never passed here."""
    edges = decision.contacts
    seeds = initial_poses(body, cad, edges, observations, max_starts=4, seat_clearance=spec.kind == 'seated')
    alternatives = [hybrid_pose(raw, item) for item in seeds]
    attempts = []
    _, rj = decode(body, *raw)
    best_rank, best, chosen = None, raw, None

    def try_pose(label, pose):
        nonlocal best_rank, best, chosen
        choice = analyze(body, cad, *pose, graph, spec)
        v, j = decode(body, *pose)
        motion = preservation(rj.astype(float), j.astype(float))
        category_ok = category_check(j) if category_check is not None else True
        entry = dict(rule=label, admitted=choice.accepted, original_roles=(choice.contacts == edges),
                     preservation=motion, category_ok=category_ok)
        attempts.append(entry)
        if not choice.accepted or choice.contacts != edges or not motion['accepted'] or not category_ok:
            return False
        report = verifier.evaluate(*pose, cad, edges)
        obstacle = cad_violation(v, body.faces, cad, report['cad'])
        contact = sum(row['status'] == 'pass' for row in report['contacts'])
        blockers = report['self_intersection']['new_pair_count']
        # Prefer a full certificate, then retain clear geometry and the declared
        # support configuration. Distances only rank seeds inside that policy.
        rank = (report['status'] == 'pass', report['checks']['naturalness'] == 'pass',
                report['ground_min_mm'] >= -1000*SURFACE_EPS_M,
                not obstacle.blocked and blockers == 0, report['checks']['support'] == 'pass',
                contact, not obstacle.blocked, -obstacle.depth, -blockers)
        entry.update(rank=rank, self_pairs=blockers,
                     pose_edit=pose_edit(body, raw, pose))
        if best_rank is None or rank > best_rank:
            best_rank, best, chosen = rank, pose, label
        return True

    try_pose('raw_pose', raw)
    hybrid_index = None
    for i, pose in enumerate(alternatives):
        if try_pose(f'analytic_lower_variant_{i}', pose) and hybrid_index is None:
            hybrid_index = i
    hybrid = alternatives[0 if hybrid_index is None else hybrid_index]
    for label, pose in (('raw_pose', raw), ('analytic_lower_hybrid', hybrid)):
        try_pose(f'{label}_finite_support_translation', _support_shift(body, cad, pose, edges))
    for label, pose in _palm_aim(body, cad, best, edges, axes, observations):
        try_pose(label, pose)
    before = chosen
    cleanup, _, diagnostics = clean_template(body, verifier, cad, *best, edges)
    try_pose(f'{before}_witness_cleanup', (cleanup, best[1]))
    return hybrid, best, dict(selected=chosen, hybrid_analytic_index=hybrid_index,
                              candidates=attempts, cleanup=diagnostics)


def verdict(rows):
    if sum(row['hybrid'] and not row['raw'] and row['distinct']['hybrid'] for row in rows) >= 4:
        return 'prefer_deterministic_hybrid'
    gains = [r for r in rows if r['curated'] and not r['hybrid'] and not r['raw'] and r['distinct']['curated']]
    if len(gains) >= 2 and {r['source'] for r in gains} == {'P5B', 'P5D'}:
        return 'initialization_gap'
    persistent = [r for r in rows if not r['curated'] and r.get('persistent_gates')]
    return 'persistent_physical_gates' if not gains and len(persistent) >= 2 else 'inconclusive'
