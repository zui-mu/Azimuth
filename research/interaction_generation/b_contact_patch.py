"""Continuous projection of declared original skin patches onto a planar support."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linprog

from .acceptance import CONTACT_GAP_M, GROUND_HEIGHT_M, support_equilibrium
from .dual_track_evaluator import _skin_patch_area
from .geometry import SURFACE_EPS_M
from .p6a_area import _clip, _rays


WINDOWS_MM = (2, 5, 10)
_AREA_EPS = 1.e-14
_LINK_EPS = 1.e-9


def _plane(surfaces):
    triangles = np.asarray(surfaces, dtype=float).reshape(-1, 3, 3)
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError('Expected finite planar surface triangles.')
    a, b = np.moveaxis(triangles[:, 1:]-triangles[:, :1], 1, 0)
    normals = np.cross(a, b)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= _AREA_EPS):
        raise ValueError('Degenerate support triangle.')
    normals /= lengths[:, None]
    origin, normal = triangles[0, 0], normals[0]
    if np.max(np.abs((triangles-origin) @ normal)) > SURFACE_EPS_M or np.any(normals @ normal < 1.-1.e-8):
        raise ValueError('Contact region must have one consistently oriented plane.')
    return triangles, origin, normal


def _projection_area(polygon, normal):
    if len(polygon) < 3:
        return 0.
    local = polygon - polygon[0]
    return abs(float(np.cross(local, np.roll(local, -1, axis=0)).sum(axis=0) @ normal))/2.


def _edges(polygon):
    yield from zip(polygon, np.roll(polygon, -1, axis=0), strict=True)


def _share_span(first, second):
    if np.any(first.max(axis=0)+_LINK_EPS < second.min(axis=0)) or np.any(
            second.max(axis=0)+_LINK_EPS < first.min(axis=0)):
        return False
    for a, b in _edges(first):
        length = np.linalg.norm(b-a)
        if length <= _LINK_EPS:
            continue
        unit = (b-a)/length
        for c, d in _edges(second):
            if np.linalg.norm(np.cross(c-a, unit)) > _LINK_EPS or np.linalg.norm(
                    np.cross(d-a, unit)) > _LINK_EPS:
                continue
            lo, hi = sorted(((c-a) @ unit, (d-a) @ unit))
            if min(length, hi)-max(0., lo) > _LINK_EPS:
                return True
    return False


def _components(faces, fragments):
    parent = list(range(len(fragments)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    incidence = defaultdict(list)
    for i, (face, polygon, _) in enumerate(fragments):
        a, b, c = faces[face]
        edge_ids = [(min(x, y), max(x, y)) for x, y in ((a, b), (b, c), (c, a))]
        candidates = {j for key in edge_ids for j in incidence[key]}
        for j in sorted(candidates):
            if root(i) != root(j) and _share_span(polygon, fragments[j][1]):
                parent[root(i)] = root(j)
        for key in edge_ids:
            incidence[key].append(i)
    totals = defaultdict(float)
    for i, (_, _, area) in enumerate(fragments):
        totals[root(i)] += area
    return list(totals.values())


def planar_patch(vertices, faces, surfaces, gap_m, *, ground=False):
    """Return projected area and skin-connected components in the finite in-window band.

    Surface triangles must form a non-overlapping planar tessellation. Distinct
    skin sheets are summed. The analytic ground has no finite CAD boundary.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    if not np.isfinite(gap_m) or gap_m <= 0.:
        raise ValueError('Expected a positive finite gap in metres.')
    if ground:
        origin, normal = np.array([0., 0., GROUND_HEIGHT_M]), np.array([0., 0., 1.])
        surfaces = (None,)
    else:
        surfaces, origin, normal = _plane(surfaces)
    mesh = vertices[faces]
    heights = (mesh-origin) @ normal
    outward = np.cross(mesh[:, 1]-mesh[:, 0], mesh[:, 2]-mesh[:, 0]) @ normal
    eligible = (outward < 0.) & (heights.min(axis=1) <= gap_m) & (
        heights.max(axis=1) >= -SURFACE_EPS_M)
    # Bound candidates in a tangent frame so finite plates also work when tilted.
    axis = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    axis /= np.linalg.norm(axis)
    frame = np.stack((axis, np.cross(normal, axis)), axis=1)
    tangent = (mesh-origin) @ frame
    lower, upper = tangent.min(axis=1), tangent.max(axis=1)
    clipped = {}
    fragments = []
    for surface in surfaces:
        candidates = eligible
        if surface is not None:
            triangle_xy = (surface-origin) @ frame
            candidates = eligible & (lower <= triangle_xy.max(axis=0)+_LINK_EPS).all(axis=1) & (
                upper >= triangle_xy.min(axis=0)-_LINK_EPS).all(axis=1)
        for i in np.flatnonzero(candidates):
            if i not in clipped:
                polygon = _clip(mesh[i], heights[i]+SURFACE_EPS_M)
                clipped[i] = _clip(polygon, gap_m-(polygon-origin) @ normal)
            polygon = clipped[i]
            if surface is not None:
                for a, b in _edges(surface):
                    polygon = _clip(polygon, (polygon-a) @ np.cross(normal, b-a))
            area = _projection_area(polygon, normal)
            if area > _AREA_EPS:
                fragments.append((i, polygon, area))
    totals = _components(faces, fragments)
    return dict(cm2=float(sum(a for _, _, a in fragments)*1.e4), fragments=len(fragments),
                patch_count=len(totals), largest_patch_cm2=max(totals, default=0.)*1.e4)


def contact_patch(vertices, faces, labels, cad, edge, cad_certificate):
    """Measure one declared positive role using the existing skin selection."""
    if edge['role'] not in ('support', 'touch'):
        raise ValueError('Only a declared positive contact has a patch.')
    vertices, faces, labels = np.asarray(vertices), np.asarray(faces), np.asarray(labels)
    ids = np.asarray(edge['samples'])
    samples = vertices[ids]
    center = samples.mean(axis=0)
    radius = np.linalg.norm(samples-center, axis=1).max()+.085
    allowed = (0, 1, 2, 3, 6, 9) if edge['body_part'] == 'pelvis' else labels[ids]
    mask = np.isin(labels, allowed) & (np.linalg.norm(vertices-center, axis=1) <= radius)
    candidate = np.flatnonzero(mask[faces].all(axis=1))
    ground = edge['surface'] == 'ground'
    surface = None if ground else cad.triangles[list(cad.regions[edge['surface']])]
    through = set()
    if not ground:
        try:
            _, origin, normal = _plane(surface)
        except ValueError as exc:
            return dict(status='unknown_nonplanar', reason=str(exc), curve={}, through_face_ids=[])
        # An original transverse witness through the back of the finite plate
        # excludes the source fragment. No depth or collision policy is changed.
        opposing = (cad.normals @ normal < -1.+1.e-8) & (
            ((cad.triangles-origin) @ normal).max(axis=1) < -SURFACE_EPS_M)
        through = {int(i) for i, j in cad_certificate.get('transverse_pairs', ()) if opposing[j]}
        through.intersection_update(candidate)
    kept = np.asarray([i for i in candidate if i not in through], dtype=int)
    legacy = _skin_patch_area(vertices, faces, labels, cad, edge)*1.e4
    window = float(edge.get('max_gap_m', CONTACT_GAP_M))*1000.
    curve = {f'{mm:g}': planar_patch(vertices, faces[kept], surface, mm/1000., ground=ground)
             for mm in sorted({*WINDOWS_MM, window})}
    return dict(status='measured', original_cm2=legacy, original_window_mm=window,
                distinct_skin_sheets_summed=True, through_face_ids=sorted(through), curve=curve)


def support_ranges(com, contacts):
    """Extremize the frozen unit-weight LP's normal-force group coefficient."""
    retained = [(i, row) for i, row in enumerate(contacts)
                if row['role'] == 'support' and row['status'] == 'pass' and len(row['points_m'])]
    rows = [row for _, row in retained]
    by_index = {i: j for j, (i, _) in enumerate(retained)}
    matrix, groups = _rays(np.asarray(com), rows)

    def equilibrium(selected):
        selected = tuple(selected)
        p = [point for j in selected for point in rows[j]['points_m']]
        n = [normal for j in selected for normal in rows[j]['normals']]
        g = [str(j) for j in selected for _ in rows[j]['points_m']]
        return support_equilibrium(com, p, n, groups=g)

    baseline = equilibrium(range(len(rows)))
    result = []
    for i, row in enumerate(contacts):
        group = by_index.get(i)
        receipt = dict(index=i, part=row['body_part'], surface=row['surface'],
                       status=baseline['status'], min_normal_load_ratio=None,
                       max_normal_load_ratio=None, without_group_status=None,
                       frozen_ray_lp_status=baseline['status'])
        if row['role'] != 'support':
            receipt['status'] = 'not_bearing_role'
        elif group is None:
            receipt.update(status='group_has_no_rays', without_group_status=baseline['status'])
        else:
            receipt['without_group_status'] = equilibrium(j for j in range(len(rows)) if j != group)['status']
            if baseline['status'] == 'pass':
                masks = np.equal(np.arange(len(rows))[:, None], groups[None, :])
                mask = masks[group].astype(float)
                floor = baseline['minimum_normal_load_fraction']
                for key, sign in (('min_normal_load_ratio', 1.), ('max_normal_load_ratio', -1.)):
                    fit = linprog(sign*mask, A_eq=matrix, b_eq=[0., 0., 1., 0., 0., 0.],
                                  A_ub=-masks.astype(float), b_ub=np.full(len(rows), -floor),
                                  bounds=(0, None), method='highs')
                    if fit.success:
                        receipt[key] = float(mask @ fit.x)
                    else:
                        receipt['status'] = 'unknown_extremum'
        result.append(receipt)
    return result
