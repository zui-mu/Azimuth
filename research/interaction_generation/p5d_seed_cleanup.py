"""Bounded geometry-only repair of self-intersections present in a template seed."""

import numpy as np
from scipy.spatial.transform import Rotation

from .boundary_funnel import decode
from .geometry import SURFACE_EPS_M
from .hand_seed import _world_rotations
from .jaw_cleanup import clean
from .p4_escape import cad_violation, passes_transition
from .p4_joint_search import _crossing_receipt


def free_shoulders(contacts, label_pairs):
    constrained = {e['body_part'] for e in contacts}
    labels = {part for pair in label_pairs for part in pair}
    return tuple(i for i, side in enumerate(('left', 'right')) if 16+i in labels and
                 not any(f'{side}_{part}' in constrained for part in ('palm', 'elbow', 'forearm')))


def opened_shoulders(q, sides, degrees):
    result = q.copy()
    for i in sides:
        delta = Rotation.from_rotvec([0., 0., np.deg2rad(degrees)*(1-2*i)])
        result[16+i] = (delta*Rotation.from_rotvec(q[16+i])).as_rotvec()
    return result


def spread_knees(body, q, joints, degrees):
    """Swing a bent knee outward around its hip–ankle line; keep the foot frame."""
    result = q.copy()
    world = _world_rotations(body, q)
    hip_side = joints[2]-joints[1]
    for side, (hip, knee, ankle) in enumerate(((1, 4, 7), (2, 5, 8))):
        axis = joints[ankle]-joints[hip]
        norm = np.linalg.norm(axis)
        if norm < 1.e-6:
            continue
        axis /= norm
        outward = float(np.cross(axis, joints[knee]-joints[hip]) @ hip_side)*(2*side-1)
        if abs(outward) < 1.e-7:
            continue
        sweep = Rotation.from_rotvec(np.sign(outward)*np.deg2rad(degrees)*axis).as_matrix()
        parent = world[body.parents[hip-1]]
        hip_local = Rotation.from_rotvec(q[hip]).as_matrix()
        ankle_local = Rotation.from_rotvec(q[ankle]).as_matrix()
        result[hip] = Rotation.from_matrix(parent.T@sweep@parent@hip_local).as_rotvec()
        result[ankle] = Rotation.from_matrix(world[knee].T@sweep.T@world[knee]@ankle_local).as_rotvec()
    return result


def select_candidate(previous, candidates):
    viable = [item for item in candidates if item['count'] < previous['count'] and
              all(item['proof'][key] == 'pass' for key, status in previous['proof'].items()
                  if status == 'pass')]
    return min(viable, key=lambda item: item['count'], default=previous)


def clean_template(body, verifier, cad, q, t, contacts):
    """Modify only a seed with matching exact witnesses; never use target poses."""
    base = verifier.evaluate(q, t, cad, contacts)
    shape = body.faces
    records = []

    def labels(report):
        return set(map(tuple, report['self_intersection']['new_label_pairs']))

    def snapshot(pose, proof):
        return dict(pose=pose, report=proof, count=proof['self_intersection']['new_pair_count'],
                    proof={key: proof['checks'][key] for key in ('contacts', 'support', 'naturalness')})

    current = snapshot(q, base)

    def consider(kind, options, diagnosed):
        nonlocal current
        if not diagnosed(labels(current['report'])):
            return
        current_vertices, _ = decode(body, current['pose'], t)
        origin_cad = cad_violation(current_vertices, shape, cad, current['report']['cad'])
        for pose, angle in options:
            if np.array_equal(current['pose'], pose):
                continue
            vertices, _ = decode(body, pose, t)
            receipt = _crossing_receipt(verifier, vertices, pose, t, contacts, exhaustive=False)
            entry = dict(kind=kind, degrees=angle, screened_pairs=receipt['new_pair_count'], selected=False)
            records.append(entry)
            after = set(map(tuple, receipt['new_label_pairs']))
            if receipt['new_pair_count'] >= current['count'] or after-labels(current['report']):
                entry['why'] = 'no_strict_reduction_or_new_region'
                continue
            proof = verifier.evaluate(pose, t, cad, contacts)
            if proof['self_intersection']['new_pairs'] != receipt['new_pairs']:
                raise ValueError('Bulk seed witness and full certificate disagree.')
            if proof['ground_min_mm'] < min(current['report']['ground_min_mm'], -1000*SURFACE_EPS_M):
                entry['why'] = 'ground'
                continue
            after_cad = cad_violation(vertices, shape, cad, proof['cad'])
            if not passes_transition(origin_cad, after_cad, allow_unchanged=True):
                entry['why'] = 'cad_regression'
                continue
            candidate = snapshot(pose, proof)
            winner = select_candidate(current, [candidate])
            if winner is current:
                entry['why'] = 'declared_contact_support_or_naturalness'
                continue
            current = winner
            origin_cad = after_cad
            entry['selected'] = True
            if not diagnosed(after):
                break

    sides = free_shoulders(contacts, labels(base))
    if sides:
        arm_labels = {16+i for i in sides}
        consider('free_upper_arm', [(opened_shoulders(q, sides, a), a) for a in (12., 20., 32.)],
                 lambda pairs: any(arm_labels.intersection(pair) for pair in pairs))
    pose = current['pose']
    if any(set(pair) <= {0, 1, 2, 3} and {1, 2}.intersection(pair) for pair in labels(current['report'])):
        _, joints = decode(body, pose, t)
        consider('pelvis_hip', [(spread_knees(body, pose, joints, a), a) for a in (5., 10.)],
                 lambda pairs: any(set(pair) <= {0, 1, 2, 3} and {1, 2}.intersection(pair) for pair in pairs))
    pose = current['pose']
    if any(set(pair) <= {7, 8, 10, 11} for pair in labels(current['report'])):
        options = []
        for degrees in (1.5, -1.5, 3., -3.):
            candidate = pose.copy()
            candidate[[10, 11], 0] += np.deg2rad(degrees)
            options.append((candidate, degrees))
        consider('distal_foot', options, lambda pairs: any(set(pair) <= {7, 8, 10, 11} for pair in pairs))
    jaw = None
    if (15, 22) in labels(current['report']):
        repaired, proof, jaw = clean(body, verifier, cad, current['pose'], t, contacts, current['report'])
        if jaw['applied']:
            current = select_candidate(current, [snapshot(repaired, proof)])
    return current['pose'], current['report'], dict(
        before=base['self_intersection']['new_pair_count'], after=current['count'],
        ground_before_mm=base['ground_min_mm'], ground_after_mm=current['report']['ground_min_mm'],
        changed=not np.array_equal(q, current['pose']), attempts=records, jaw=jaw)
