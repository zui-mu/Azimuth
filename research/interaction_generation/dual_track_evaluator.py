"""Opt-in P5 scoring. Frozen certificates and reference readings remain intact."""

from copy import deepcopy

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .acceptance import estimated_com, support_equilibrium
from .boundary_funnel import decode, under_space, UNDER_FRACTION, TORSO_CAP_DEG, KNEE_CAP_DEG
from .geometry import SURFACE_EPS_M
from .p4_support import contact_hull
from .p5_contact_overlap import OverlapPolicy, inspect_declared_overlap
from .solver_core import sample_atlas


PRODUCT_OVERLAP = OverlapPolicy(.003, .018, .000045)
CONTACT_CLEARANCE_M = .005
MIN_SUPPORT_AREAS_M2 = {'pelvis': .0004, 'left_sole': .0003, 'right_sole': .0003,
                        'left_palm': .0002, 'right_palm': .0002}


def adapted_readings(readings, exempted):
    optional = {(e['body_part'], e['surface']) for e in exempted}
    result = deepcopy(readings)
    for reading in result:
        for clause in reading['clauses']:
            if (clause['part'], clause.get('surface')) in optional and clause['value'] in {'touch', 'bearing'}:
                clause['required'] = False
    return result


def support_patch(points, normal):
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return 0.
    _, _, frame = np.linalg.svd(np.asarray(normal).reshape(1, 3), full_matrices=True)
    try:
        return float(ConvexHull((points-points.mean(axis=0)) @ frame[1:].T).volume)
    except QhullError:
        return 0.


def _recovered_rows(rows, edges, overlap):
    fixed = deepcopy(rows)
    if overlap['status'] != 'pass':
        return fixed
    for patch in overlap['patches']:
        index = patch['contact_index']
        row, edge = fixed[index], edges[index]
        points = {tuple(p): tuple(n) for p, n in zip(row['points_m'], row['normals'], strict=True)}
        points.update({tuple(p): tuple(n) for p, n in zip(patch['points_m'], patch['normals'], strict=True)})
        count = max(row['close_count'], len(points))
        required = 1 if edge['role'] == 'touch' else max(min(3, len(edge['samples'])), int(np.ceil(.15*len(edge['samples']))))
        row.update(status='pass' if count >= required else 'fail', close_count=count,
                   points_m=list(points), normals=list(points.values()))
    return fixed


def _skin_patch_area(vertices, faces, labels, cad, edge, *, allowance_m=0.):
    """Sum projected original skin faces inside the declared support window.

    Legacy contact samples establish location and admissible load rays. Dense
    skin in the same part measures the patch without filling holes between rays.
    """
    samples = np.asarray(edge['samples'])
    if edge['body_part'] == 'pelvis':
        label_ok = np.isin(labels, (0, 1, 2, 3, 6, 9))
    else:
        label_ok = np.isin(labels, labels[samples])
    center = vertices[samples].mean(axis=0)
    radius = np.linalg.norm(vertices[samples]-center, axis=1).max()+.085
    members = label_ok & (np.linalg.norm(vertices-center, axis=1) <= radius)
    candidate = faces[members[faces].all(axis=1)]
    if not len(candidate):
        return 0.
    ids, inverse = np.unique(candidate, return_inverse=True)
    points = vertices[ids]
    surface = edge['surface']
    if surface == 'ground':
        normals = np.broadcast_to([0., 0., 1.], points.shape)
        gap = points[:, 2]
        distance = np.abs(gap)
    else:
        query = cad.nearest(points, surface)
        normals, distance = query.normal, query.distance_m
        gap = np.sum((points-query.closest_m)*normals, axis=1)
    close = (gap >= -allowance_m-SURFACE_EPS_M) & (distance <= edge.get('max_gap_m', .010))
    selected = close[inverse].reshape(-1, 3).all(axis=1)
    tris = vertices[candidate[selected]]
    norms = normals[inverse.reshape(-1, 3)[selected]].mean(axis=1)
    cross = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
    return float(np.maximum(-np.sum(cross*norms, axis=1), 0).sum()/2.)


def _support(receipt_rows, vertices, joints, atlas, faces, labels, cad, edges, shallow=()):
    bearing = [r for r in receipt_rows if r['role'] == 'support']
    com = estimated_com(joints)
    checks = []
    for index, (edge, row) in enumerate(zip(edges, receipt_rows, strict=True)):
        if row['role'] != 'support':
            continue
        points = np.asarray(row['points_m'])
        normals = np.asarray(row['normals'])
        part = row['body_part']
        area = _skin_patch_area(vertices, faces, labels, cad, edge, allowance_m=.003 if index in shallow else 0.)
        alignment = None
        if part in atlas and part != 'pelvis' and len(points) and len(atlas[part]) >= 3:
            cloud = vertices[atlas[part]]
            _, _, directions = np.linalg.svd(cloud-cloud.mean(axis=0), full_matrices=False)
            joint = (20 if part.endswith('_palm') else 7)+int(part.startswith('right'))
            normal = directions[-1]
            normal *= 1. if normal @ (cloud.mean(axis=0)-joints[joint]) >= 0. else -1.
            alignment = float(np.min(-normals @ normal))
        area_min = MIN_SUPPORT_AREAS_M2.get(part, .0002)
        checks.append(dict(body_part=part, surface=row['surface'], effective_projected_area_m2=area,
                           load_ray_hull_area_m2=support_patch(points, normals.mean(axis=0)) if len(points) else 0.,
                           required_area_m2=area_min, facing_cosine=alignment,
                           passed=bool(row['status'] == 'pass' and area >= area_min and
                                       (alignment is None or alignment >= .5))))
    points, normals, groups = [], [], []
    for i, row in enumerate(bearing):
        if row['status'] != 'pass' or not row['points_m']:
            continue
        p, n = np.asarray(row['points_m']), np.asarray(row['normals'])
        keep = contact_hull(p, n)
        points.extend(p[keep])
        normals.extend(n[keep])
        groups.extend([f"{i}:{row['body_part']}"]*len(keep))
    lp = support_equilibrium(com, points, normals, groups=groups)
    margin = None
    if lp['status'] == 'pass' and all(row['status'] == 'pass' for row in bearing):
        angles = np.arange(8)*np.pi/4
        directions = np.c_[np.cos(angles), np.sin(angles), np.zeros(8)]
        low, high = 0., .256
        for _ in range(12):
            step = (low+high)/2
            if all(support_equilibrium(com+step*d, points, normals, groups=groups)['status'] == 'pass'
                   for d in directions):
                low = step
            else:
                high = step
        margin = float(low*np.cos(np.pi/8)*1000)
    return dict(passed=bool(bearing and all(r['passed'] for r in checks) and lp['status'] == 'pass'),
                groups=checks, com_m=com.tolist(), margin_mm=margin, equilibrium=lp)


def _clearance(vertices, faces, cad, contacts, labels):
    """Nearest original CAD for every body vertex, with scoped positive-contact exemptions."""
    nearest = cad.nearest(vertices)
    exempt = np.zeros(len(vertices), dtype=bool)
    for edge in contacts:
        if edge['role'] not in {'support', 'touch'} or edge['surface'] not in cad.regions:
            continue
        sample_ids = np.asarray(edge['samples'])
        scoped = np.isin(labels, labels[sample_ids])
        # Keep finger/seat-edge bypass local to explicitly bound faces or nearby patch samples.
        if 'body_face_ids' in edge:
            scoped = np.isin(np.arange(len(vertices)), np.unique(faces[edge['body_face_ids']]))
        else:
            scoped &= (np.linalg.norm(vertices-vertices[sample_ids].mean(axis=0), axis=1) <=
                       np.linalg.norm(vertices[sample_ids]-vertices[sample_ids].mean(axis=0), axis=1).max()+.020)
            if edge['body_part'] in ('left_palm', 'right_palm'):
                fold = 15*int(edge['body_part'] == 'right_palm')
                # Free fingers of the declared hand can hover above the same region.
                # The actual overlap proof continues to require scoped original faces.
                scoped |= np.isin(labels, np.arange(25+fold, 40+fold))
        exempt |= scoped & np.isin(nearest.face_id, cad.regions[edge['surface']])
    bad = np.flatnonzero(~exempt & (nearest.distance_m < CONTACT_CLEARANCE_M-SURFACE_EPS_M))
    minimum = float(nearest.distance_m[~exempt].min()*1000) if (~exempt).any() else None
    return dict(passed=not len(bad), minimum_mm=minimum, vertex_ids=bad.tolist(),
                by_joint={int(i): int((labels[bad] == i).sum()) for i in np.unique(labels[bad])})


def _evidence(scorer, body, q, t, cad, original, readings):
    # The frozen scorer expects a load dictionary even when the LP had no rays.
    support = {'normal_load_fractions': {}, **original['support']}
    return scorer.pose_evidence(body, q, t, cad, dict(original, support=support), readings)


def _score(scorer, body, q, t, cad, original, readings, physical, support, rows):
    observed = _evidence(scorer, body, q, t, cad, original, readings)
    observed['physical'] = physical
    if physical:
        bearing = [row for row in rows if row['role'] == 'support' and row['status'] == 'pass']
        loads = support['equilibrium']['normal_load_fractions']
        floor = support['equilibrium'].get('minimum_normal_load_fraction') or .01
        observed['supports'] = [f"{r['body_part']}|{r['surface']}" for i, r in enumerate(bearing)
                                if loads.get(f"{i}:{r['body_part']}", 0) >= floor-1.e-7]
        for row in rows:
            key = f"{row['body_part']}|{row['surface']}"
            if row['role'] == 'touch' and key in observed['contacts'] and row['status'] == 'pass':
                observed['contacts'][key]['touch'] = True
    return scorer.score_intent(readings, observed)


def evaluate(verifier, q, t, cad, contacts, *, scorer, readings, decision=None, spec=None,
             certificate=None, policy=PRODUCT_OVERLAP, anchor=None):
    """Return the raw strict certificate plus separate P5 enhanced-track decisions."""
    contacts = list(contacts)
    original = verifier.evaluate(q, t, cad, contacts) if certificate is None else certificate
    body = verifier.body
    vertices, joints = decode(body, q, t)
    labels = body.weights.numpy().argmax(axis=1)
    atlas = sample_atlas(body)
    clearance = _clearance(vertices, body.faces, cad, contacts, labels)
    revised = adapted_readings(readings, decision.exempted if decision else ())
    geometry_pass = True
    compensation = None
    if decision and 'compensation' in decision.metrics and anchor is not None:
        _, before = decode(body, *anchor)
        up = np.array([before[12]-before[0], joints[12]-joints[0]], dtype=float)
        up /= np.linalg.norm(up, axis=1, keepdims=True).clip(1.e-8)
        torso = float(np.rad2deg(np.arccos(np.clip(up[0] @ up[1], -1., 1.))))
        knees = float(np.rad2deg(np.maximum(q[[4, 5], 0]-np.asarray(anchor[0])[[4, 5], 0], 0.).max()))
        geometry_pass = torso <= TORSO_CAP_DEG and knees <= KNEE_CAP_DEG
        compensation = dict(torso_change_deg=torso, extra_knee_flex_deg=knees, passed=geometry_pass)
    spatial = None
    if spec and spec.under_surface:
        trunk = vertices[np.isin(labels, (0, 3, 6, 9, 12, 13, 14, 15, 22, 23, 24))]
        dims = decision.metrics['target_dimensions_m'] if decision else {}
        spatial = under_space(cad, spec.under_surface, trunk.min(axis=0), trunk.max(axis=0),
                              max(dims.get('hip_width', 0.), dims.get('shoulder_width', 0.)))
        geometry_pass &= bool(spatial['open_sides'] and spatial['contained_fraction'] >= UNDER_FRACTION and
                              spatial['underside_clearance_mm'] is not None and spatial['underside_clearance_mm'] >= 0.)
    shared = (original['ground_min_mm'] >= -1000*SURFACE_EPS_M and
              original['self_intersection']['status'] == 'pass' and original['checks']['naturalness'] == 'pass' and
              clearance['passed'] and geometry_pass and (decision is None or decision.accepted))
    overlap = inspect_declared_overlap(vertices, body.faces, cad, contacts, original['cad'], policy)
    a_rows = original['contacts']
    b_rows = _recovered_rows(a_rows, contacts, overlap)
    args = (vertices, joints, atlas, body.faces, labels, cad, contacts)
    a_support = _support(a_rows, *args)
    shallow = tuple(p['contact_index'] for p in overlap['patches']) if overlap['status'] == 'pass' else ()
    b_support = a_support if b_rows == a_rows and not shallow else _support(b_rows, *args, shallow=shallow)
    a_pass = bool(original['status'] == 'pass' and shared and a_support['passed'])
    b_pass = bool(shared and overlap['status'] == 'pass' and b_support['passed'] and
                  b_rows and all(row['status'] == 'pass' for row in b_rows))
    raw = scorer.score_intent(readings, _evidence(scorer, body, q, t, cad, original, readings))
    return dict(strict_certificate=original, frozen_research=raw,
                track_a=dict(physical=a_pass, support=a_support,
                             intent=_score(scorer, body, q, t, cad, original, revised, a_pass, a_support, a_rows)),
                track_b=dict(physical=b_pass, support=b_support,
                             intent=_score(scorer, body, q, t, cad, original, revised, b_pass, b_support, b_rows)),
                nondeclared_clearance=clearance, overlap=overlap, spatial=spatial, compensation=compensation)
