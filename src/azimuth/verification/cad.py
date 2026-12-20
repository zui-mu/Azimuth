# Source: interaction_generation/geometry.py at efec0aeb67645fcf50db241fbb936165fa0628b9.
# Original SHA-256: b7845d0f0200e853903da88764d59f79bbf52f607263921ad7e7f11ecc785699.
# Adapted collision predicates only. R4-C owns CAD decoding and surface regions.
"""Original-triangle queries and independent interference measurements, in metres."""
from types import SimpleNamespace

import numpy as np

from .policies import SURFACE_EPS_M, SMPLX_MOUTH_BOUNDARY_EDGES


def _mesh_arrays(vertices, faces):
    v = np.array(vertices, dtype=np.float64, order="C")
    raw_faces = np.asarray(faces)
    if not np.issubdtype(raw_faces.dtype, np.integer):
        raise ValueError("Triangle indices must be integers.")
    f = np.array(raw_faces, dtype=np.int64, order="C")
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected finite mesh vertices shaped (N, 3).")
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Expected a nonempty triangle array with valid mesh indices.")
    return v, f


def oriented_closed(faces):
    _, counts, orientation = _boundary_data(faces)
    return bool(np.all(counts == 2) and np.all(orientation == 0))


def _boundary_data(faces):
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    orientation = np.bincount(inverse, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1))
    return directed[counts[inverse] == 1], counts, orientation


def _triangle_bounds(triangles):
    return np.concatenate((triangles.min(axis=1), triangles.max(axis=1)), axis=1)


def _spatial_index(bounds):
    from rtree import index
    return index.Index(((i, row.tolist(), None) for i, row in enumerate(bounds)),
                       properties=index.Property(dimension=3))


def triangle_evidence(first, second):
    import igl
    hit, coplanar, source, target = igl.tri_tri_intersection_test_3d(
        *(p.reshape(1, 3) for p in (*first, *second)))
    crossing = False
    if hit and not coplanar and np.linalg.norm(source - target) > SURFACE_EPS_M:
        middle = ((source + target) * .5).reshape(3)
        crossing = _in_face_interior(first, middle) and _in_face_interior(second, middle)
    return bool(hit), bool(crossing), bool(coplanar)


def _triangle_relation(first, second):
    return triangle_evidence(first, second)[:2]


def _in_face_interior(triangle, point):
    a, b = triangle[1:] - triangle[0]
    d = point - triangle[0]
    ab, aa, bb = a @ b, a @ a, b @ b
    det = aa * bb - ab * ab
    if det <= 0:
        return False
    u = (bb * (a @ d) - ab * (b @ d)) / det
    v = (aa * (b @ d) - ab * (a @ d)) / det
    return bool(min(u, v, 1 - u - v) > 1e-10)


def _strictly_inside(points, vertices, faces, nearest):
    """Evaluate exact solid angle for points strictly within the bounding box."""
    import igl
    cells = vertices[faces].reshape(-1, 3)
    low, high = cells.min(axis=0), cells.max(axis=0)
    within = np.all((points > low + SURFACE_EPS_M) & (points < high - SURFACE_EPS_M), axis=1)
    ids = np.flatnonzero(within)
    if not len(ids):
        return []
    inside = np.abs(igl.winding_number(vertices, faces, points[ids])) > 0.5
    ids = ids[inside]
    if len(ids):
        ids = ids[nearest(points[ids]) > SURFACE_EPS_M]
    return ids.tolist()


def _separated_body_cap(v, f, cad, expected_opening_edges):
    """Close an explicitly declared boundary for containment when it is away from the CAD."""
    boundary, counts, orientation = _boundary_data(f)
    if len(boundary) != expected_opening_edges or np.any(counts > 2) or np.any(orientation[counts == 2]):
        return None
    if not (np.array_equal(np.sort(boundary[:, 0]), np.sort(boundary[:, 1])) and
            len(np.unique(boundary[:, 0])) == len(boundary)):
        return None
    next_vertex = dict(boundary)
    cursor = first = boundary[0, 0]
    for _ in range(len(boundary) - 1):
        cursor = next_vertex[cursor]
        if cursor == first:
            return None
    if next_vertex[cursor] != first:
        return None
    points = v[boundary[:, 0]]
    bound = np.r_[points.min(axis=0) - SURFACE_EPS_M, points.max(axis=0) + SURFACE_EPS_M]
    if next(cad.index.intersection(bound), None) is not None:
        return None
    cap_faces = np.c_[boundary[:, ::-1], np.full(len(boundary), len(v))]
    closed_v = np.vstack((v, points.mean(axis=0)))
    closed_f = np.vstack((f, cap_faces))
    if not oriented_closed(closed_f):
        return None
    return closed_v, closed_f


def check_meshes(vertices, faces, furniture):
    """Check exact triangle intersections and both directions of solid containment."""
    import igl
    body_opening_edges = SMPLX_MOUTH_BOUNDARY_EDGES
    points, ids = furniture.vertices, furniture.faces
    bounds = _triangle_bounds(points[ids])
    cad = SimpleNamespace(vertices=points, faces=ids, triangles=points[ids],
                          bounds=bounds, closed=furniture.oriented_closed,
                          index=_spatial_index(bounds))
    v, f = _mesh_arrays(vertices, faces)
    triangles = v[f]
    bounds = _triangle_bounds(triangles)
    cad_low, cad_high = cad.bounds[:, :3].min(axis=0), cad.bounds[:, 3:].max(axis=0)
    possibly_overlapping = np.flatnonzero(
        np.all((bounds[:, :3] <= cad_high) & (bounds[:, 3:] >= cad_low), axis=1))
    pairs, transverse = [], []
    for body_id in possibly_overlapping:
        for cad_id in cad.index.intersection(bounds[body_id]):
            hit, crossing = _triangle_relation(triangles[body_id], cad.triangles[cad_id])
            if hit:
                pair = [int(body_id), int(cad_id)]
                pairs.append(pair)
                if crossing:
                    transverse.append(pair)

    body_closed = oriented_closed(f)
    containment = (v, f) if body_closed else (
        _separated_body_cap(v, f, cad, body_opening_edges) if body_opening_edges else None)
    body_inside = []
    if cad.closed:
        body_inside = _strictly_inside(v, cad.vertices, cad.faces, lambda p: np.sqrt(
            np.maximum(igl.point_mesh_squared_distance(p, cad.vertices, cad.faces)[0], 0)))
    cad_inside = []
    if containment is not None:
        solid_v, solid_f = containment
        def body_distance(points):
            return np.sqrt(np.maximum(igl.point_mesh_squared_distance(points, solid_v, solid_f)[0], 0))
        cad_inside = _strictly_inside(cad.vertices, solid_v, solid_f, body_distance)
    body_low, body_high = bounds[:, :3].min(axis=0), bounds[:, 3:].max(axis=0)
    bounding_overlap = np.all((body_low <= cad_high) & (body_high >= cad_low))
    if pairs or body_inside or cad_inside:
        status = "fail"
    elif not cad.closed or (bounding_overlap and containment is None):
        status = "uncertain"
    else:
        status = "pass"
    return dict(status=status, surface_pair_count=len(pairs), transverse_pair_count=len(transverse),
                surface_pairs=sorted(pairs), transverse_pairs=sorted(transverse),
                inside_body_vertices=len(body_inside), inside_cad_vertices=len(cad_inside),
                inside_body_ids=body_inside, inside_cad_ids=cad_inside,
                cad_closed=cad.closed, body_closed=body_closed,
                containment_uses_separated_body_cap=not body_closed and containment is not None)
