"""Original metric collision and seat/floor assessment extracted from azimuth.collision."""

import numpy as np

from azimuth.core.math import box_signed_distance
from azimuth.human.regions import body_regions


TRIANGLE_TOLERANCE_M = 0.0001


def _template_array(template):
    if hasattr(template, "detach"):
        template = template.detach().cpu().numpy()
    data = np.asarray(template)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError("Expected the native SMPL-X rest template with shape (V, 3)")
    return data


def triangle_box_hits(triangles, low, high, tolerance_m=TRIANGLE_TOLERANCE_M):
    low, high = np.asarray(low, dtype=float) + tolerance_m, np.asarray(high, dtype=float) - tolerance_m
    if np.any(high <= low):
        return 0
    broad = np.all((triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= high), axis=1)
    if not broad.any():
        return 0
    centered = triangles[broad] - (low + high) / 2
    edges = np.roll(centered, -1, axis=1) - centered
    normal = np.cross(edges[:, 0], edges[:, 1])
    edge_axes = np.cross(edges[:, :, None], np.eye(3)[None, None, :, :]).reshape(-1, 9, 3)
    axes = np.concatenate([normal[:, None], edge_axes], axis=1)
    projected = np.einsum("tvc,tac->tva", centered, axes)
    radii = np.abs(axes) @ ((high - low) / 2)
    overlaps = (projected.min(axis=1) <= radii) & (projected.max(axis=1) >= -radii)
    return int(np.all(overlaps, axis=1).sum())


def _mesh_winding(triangles, point):
    """Measure enclosure for a box that has no crossing surface triangles."""
    vectors = triangles - point
    a, b, c = vectors.transpose(1, 0, 2)
    la, lb, lc = np.linalg.norm(vectors, axis=2).T
    determinant = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (
        la * lb * lc
        + la * np.einsum("ij,ij->i", b, c)
        + lb * np.einsum("ij,ij->i", a, c)
        + lc * np.einsum("ij,ij->i", a, b)
    )
    return float(np.arctan2(determinant, denominator).sum() / (2 * np.pi))


def _minimum_mm(points):
    return float(1000 * points.min()) if len(points) else None


def assess_mesh(vertices, faces, chair, template):
    """Diagnose one fitted mesh in chair coordinates. Distances are in millimetres.

    The component tests use the full mesh triangles; sampled depth uses mesh
    vertices, edge midpoints and face centroids. Positive gaps are above the
    support plane. A seat-side gap requires a candidate within the footprint.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    rest = _template_array(template)
    if (vertices.shape != rest.shape or not len(vertices) or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected a finite indexed mesh aligned with the rest template")

    components = component_metrics(vertices, faces, chair["collision_boxes"])
    seat = chair["seat_contact"]
    floor = chair["floor_z"]
    seat_minimum, foot_minimum = {}, {}
    for side, regions in body_regions(rest).items():
        candidates = vertices[regions["seat"]]
        in_seat = (
            (seat["x"][0] <= candidates[:, 0]) & (candidates[:, 0] <= seat["x"][1])
            & (seat["y"][0] <= candidates[:, 1]) & (candidates[:, 1] <= seat["y"][1])
        )
        seat_minimum[side] = _minimum_mm(candidates[in_seat, 2] - seat["z"])
        foot_minimum[side] = {
            region: _minimum_mm(vertices[regions[region], 2] - floor)
            for region in ("heel", "forefoot")
        }
    floor_minimum = float(1000 * (vertices[:, 2].min() - floor))
    return {
        **components,
        "seat_gap_mm": seat_minimum,
        "feet_gap_mm": foot_minimum,
        "floor_minimum_gap_mm": floor_minimum,
        "ground_penetration_mm": max(0., -floor_minimum),
    }


def component_metrics(vertices, faces, boxes, *, enclosure=True):
    """Preserve caller precision: Expanded uses float64, Placement float32."""
    if not boxes:
        raise ValueError("Missing collision boxes")
    triangles = vertices[faces]
    midpoints = ((triangles + np.roll(triangles, -1, axis=1)) * 0.5).reshape(-1, 3)
    samples = np.concatenate([vertices, midpoints, triangles.mean(axis=1)])
    depth_by_box, counts, enclosed = {}, {}, []
    for box in boxes:
        name, low, high = box["name"], box["min"], box["max"]
        depth_by_box[name] = max(0.0, -1000 * float(box_signed_distance(samples, box).min()))
        counts[name] = triangle_box_hits(triangles, low, high)
        if enclosure and not counts[name]:
            center = (np.asarray(low) + np.asarray(high)) / 2
            if abs(_mesh_winding(triangles, center)) >= 0.5:
                enclosed.append(name)

    return {
        "triangle_inset_tolerance_mm": TRIANGLE_TOLERANCE_M * 1000,
        "intersecting_triangles_by_component": counts,
        **({"components_enclosed_by_human_mesh": enclosed} if enclosure else {}),
        "sampled_penetration_mm_by_component": depth_by_box,
        "maximum_sampled_penetration_mm": max(depth_by_box.values(), default=0.),
    }
