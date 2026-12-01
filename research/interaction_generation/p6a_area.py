"""Read-only comparison of dense seat geometry, product area, and static LP."""

import numpy as np
from scipy.optimize import linprog

from .acceptance import FRICTION, support_equilibrium
from .dual_track_evaluator import _skin_patch_area
from .geometry import SURFACE_EPS_M


def _clip(polygon, signed):
    result = []
    for i in range(len(polygon)):
        a, b = polygon[i-1], polygon[i]
        da, db = signed[i-1], signed[i]
        if (da >= 0.) != (db >= 0.):
            result.append(a + da / (da-db) * (b-a))
        if db >= 0.:
            result.append(b)
    return np.asarray(result).reshape(-1, 3)


def clipped_patch(skin, seat, gap_m):
    """Clip downward skin triangles into the finite, upward, horizontal seat prism."""
    total, count = 0., 0
    for surface in seat:
        z = surface[0, 2]
        if np.ptp(surface[:, 2]) > SURFACE_EPS_M:
            raise ValueError('P6A finite seat comparison requires a horizontal surface.')
        inside_height = (skin[:, :, 2].min(axis=1) <= z+gap_m) & (
            skin[:, :, 2].max(axis=1) >= z-SURFACE_EPS_M)
        lo, hi = surface[:, :2].min(axis=0), surface[:, :2].max(axis=0)
        inside_bounds = (skin[:, :, :2].min(axis=1) <= hi).all(axis=1) & (
            skin[:, :, :2].max(axis=1) >= lo).all(axis=1)
        for index in np.flatnonzero(inside_height & inside_bounds):
            triangle = skin[index]
            if np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])[2] >= 0.:
                continue
            polygon = _clip(triangle, triangle[:, 2]-z+SURFACE_EPS_M)
            polygon = _clip(polygon, z+gap_m-polygon[:, 2])
            for a, b in zip(surface, np.roll(surface, -1, axis=0), strict=True):
                dx, dy = (b-a)[:2]
                polygon = _clip(polygon, dx*(polygon[:, 1]-a[1])-dy*(polygon[:, 0]-a[0]))
            xy = polygon[:, :2]
            x, y = xy.T
            area = abs(float(x @ np.roll(y, -1)-y @ np.roll(x, -1)))/2
            if area > 1.e-14:
                total += area
                count += 1
    # Count finite face fragments. A body face can cross the seat triangulation.
    return total*1.e4, count


def area_audit(vertices, faces, labels, cad, edge):
    seat = cad.triangles[list(cad.regions['seat'])]
    if np.ptp(seat[:, :, 2]) > SURFACE_EPS_M:
        raise ValueError('The archived seat is not a single horizontal plane.')
    seat_z = float(seat[0, 0, 2])
    samples = vertices[edge['samples']]
    center = samples.mean(axis=0)
    radius = np.linalg.norm(samples-center, axis=1).max()+.085
    regional = np.isin(labels, (0, 1, 2, 3, 6, 9))
    local = regional & (np.linalg.norm(vertices-center, axis=1) <= radius)
    candidate = faces[local[faces].all(axis=1)]
    mesh = vertices[candidate]
    cross = np.cross(mesh[:, 1]-mesh[:, 0], mesh[:, 2]-mesh[:, 0])
    query = cad.nearest(vertices, 'seat')
    gap = np.einsum('ij,ij->i', vertices-query.closest_m, query.normal)
    projected = vertices.copy()
    projected[:, 2] = seat_z
    inside = cad.nearest(projected, 'seat').distance_m <= SURFACE_EPS_M
    limit = edge.get('max_gap_m', .010)
    close = (gap >= -SURFACE_EPS_M) & (query.distance_m <= limit)
    face_inside = inside[candidate].all(axis=1)
    face_close = close[candidate].all(axis=1)
    centroid = mesh.mean(axis=1)
    ch = cad.nearest(centroid, 'seat')
    centroid_close = (ch.distance_m <= limit) & (
        ((centroid-ch.closest_m)*ch.normal).sum(axis=1) >= -SURFACE_EPS_M)
    oriented = -np.sum(cross*query.normal[candidate].mean(axis=1), axis=1)

    def stage(mask, areas):
        return dict(faces=int(mask.sum()), projected_cm2=float(areas[mask].sum()*5000.))

    stages = dict(
        label_only_faces=int(regional[faces].all(axis=1).sum()),
        region=stage(np.ones(len(mesh), dtype=bool), abs(cross[:, 2])),
        finite_inside=stage(face_inside, abs(cross[:, 2])),
        finite_all_vertices=stage(face_inside & face_close, abs(cross[:, 2])),
        finite_centroid=stage(face_inside & centroid_close, abs(cross[:, 2])),
        finite_facing=stage(face_inside & face_close & (oriented > 0.), oriented),
        production_window=stage(face_close, abs(cross[:, 2])),
        production_facing=stage(face_close & (oriented > 0.), oriented),
    )
    actual = _skin_patch_area(vertices, faces, labels, cad, edge)*1.e4
    if not np.isclose(stages['production_facing']['projected_cm2'], actual, atol=1.e-8):
        raise ValueError('The diagnostic does not reproduce the frozen area implementation.')

    signed_mm = (vertices[:, 2]-seat_z)*1000.
    # Full labelled skin and the production local footprint are separately visible.
    cohort = dict(labelled=regional, local=local, finite_local=inside & local)
    distances = {}
    for name, mask in cohort.items():
        values = signed_mm[mask]
        fm = faces[mask[faces].all(axis=1)]
        distances[name] = dict(
            vertices=len(values), quantiles_mm=np.percentile(values, (0, 5, 25, 50)),
            negative_vertices=int(np.count_nonzero(values < -1000*SURFACE_EPS_M)),
            windows={m: dict(vertices=int(np.count_nonzero(abs(values) < m)),
                             faces=int(np.count_nonzero((abs(signed_mm[fm]) < m).all(axis=1))))
                     for m in (2, 5, 10)})
    clips = {f'{mm:g}': dict(zip(('cm2', 'fragments'), clipped_patch(mesh, seat, mm/1000.),
                               strict=True)) for mm in sorted({2., 5., 10., limit*1000.})}
    sparse = query.distance_m[edge['samples']]*1000.
    return dict(seat_z_m=seat_z, window_mm=limit*1000., distances=distances,
                sparse_distances_mm=sparse, stages=stages, clipped=clips, production_cm2=actual), (
                    vertices[local], signed_mm[local], inside[local], seat)


def _rays(com, rows):
    wrench, groups = [], []
    for i, row in enumerate(rows):
        for p, normal in zip(row['points_m'], row['normals'], strict=True):
            normal = np.asarray(normal)
            axis = np.eye(3)[np.argmin(np.abs(normal))]
            tangent = np.cross(axis, normal)
            tangent /= np.linalg.norm(tangent)
            bitangent = np.cross(normal, tangent)
            for direction in (tangent, -tangent, bitangent, -bitangent):
                force = normal + FRICTION*direction
                wrench.append(np.r_[force, np.cross(p-com, force)])
                groups.append(i)
    return np.asarray(wrench, dtype=float).reshape(-1, 6).T, np.asarray(groups)


def load_interval(com, contacts):
    """Use the frozen wrench basis and its 1% per-group normal load constraints."""
    com = np.asarray(com)
    rows = [r for r in contacts if r['role'] == 'support' and r['status'] == 'pass']
    seat_ids = [i for i, r in enumerate(rows) if (r['body_part'], r['surface']) == ('pelvis', 'seat')]
    matrix, groups = _rays(com, rows)
    names = [f"{r['body_part']}@{r['surface']}" for r in rows]
    without = [r for i, r in enumerate(rows) if i not in seat_ids]
    p = [point for r in without for point in r['points_m']]
    n = [normal for r in without for normal in r['normals']]
    g = [f"{i}:{r['body_part']}" for i, r in enumerate(without) for _ in r['points_m']]
    counterfactual = support_equilibrium(com, p, n, groups=g)
    result = dict(admitted_groups=names, seat_admitted=bool(seat_ids), min_load_ratio=None,
                  max_load_ratio=None, without_seat=counterfactual['status'],
                  without_seat_groups=[f"{r['body_part']}@{r['surface']}" for r in without],
                  floor_normal_load_fraction=.01)
    if len(groups):
        group_rows = np.equal(np.arange(len(rows))[:, None], groups[None, :])
        objective = matrix[2]*np.isin(groups, seat_ids)
        for key, sign in (('min_load_ratio', 1.), ('max_load_ratio', -1.)):
            fit = linprog(sign*objective, A_eq=matrix, b_eq=[0., 0., 1., 0., 0., 0.],
                          A_ub=-group_rows.astype(float), b_ub=np.full(len(rows), -.01),
                          bounds=(0, None), method='highs')
            result['admitted_lp_status'] = ('pass' if fit.success else 'fail' if fit.status == 2 else 'uncertain')
            if fit.success and seat_ids:
                result[key] = float(objective @ fit.x)
    return result


def attribution(other_gate, clipped_near_cm2, measured_cm2, required_cm2):
    if other_gate:
        return 'mixed_failure_gates'
    if clipped_near_cm2 >= required_cm2 > measured_cm2:
        return 'metric_undercount'
    return 'insufficient_contact_patch'
