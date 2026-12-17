"""Collision and seat-contact calculations for the metric chair scene."""

from collections.abc import Mapping

import numpy as np

from .geometry import box_signed_distance


TRIANGLE_TOLERANCE_M = 0.0001
SIDES = {"left": 1, "right": -1}  # Native SMPL-X +X is the person's left.

# Provenance for the three mesh predicates below: extracted from
# research/geometry_refiner/contact_geometry.py and upper_refiner.py::_hits,
# SHA-256 b9abe4b340e724083675b5b79c46ebd8e3e982d00e5f9a327cac6904fd7bfc44.
# The numerical operations are unchanged; only the entry points moved so that
# callers other than the frozen refiner can reuse them.

REGIONS = {
    "torso": [0, 3, 6, 9, 12, 13, 14],
    "left_upper_arm": [16], "left_forearm": [18], "left_hand": [20, *range(25, 40)],
    "right_upper_arm": [17], "right_forearm": [19], "right_hand": [21, *range(40, 55)],
    "left_thigh": [1], "left_calf": [4], "left_foot": [7, 10],
    "right_thigh": [2], "right_calf": [5], "right_foot": [8, 11],
    "head": [15, 22, 23, 24],
}


def triangle_pairs_intersect(first, second, tolerance=1e-8):
    """Separating-axis test including coplanar triangle edge normals."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 3 or first.shape[1:] != (3, 3):
        raise ValueError("Expected matching N x 3 x 3 triangle arrays")
    if not len(first):
        return np.empty(0, dtype=bool)
    edges_a = np.roll(first, -1, axis=1) - first
    edges_b = np.roll(second, -1, axis=1) - second
    normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    axes = np.concatenate((normal_a[:, None], normal_b[:, None],
                           np.cross(edges_a[:, :, None], edges_b[:, None]).reshape(-1, 9, 3),
                           np.cross(edges_a, normal_a[:, None]),
                           np.cross(edges_b, normal_b[:, None])), axis=1)
    lengths = np.linalg.norm(axes, axis=-1, keepdims=True)
    axes = axes / np.maximum(lengths, 1e-15)
    projected_a = np.einsum("nvc,nac->nva", first, axes)
    projected_b = np.einsum("nvc,nac->nva", second, axes)
    overlap = ((projected_a.min(axis=1) <= projected_b.max(axis=1) + tolerance)
               & (projected_b.min(axis=1) <= projected_a.max(axis=1) + tolerance))
    return overlap.all(axis=1)


def checked_region_pairs():
    """Body-region pairs that may legitimately touch but must not intersect."""
    pairs = set()
    for side, other in (("left", "right"), ("right", "left")):
        for part in ("forearm", "hand"):
            a = f"{side}_{part}"
            targets = ["torso", "left_thigh", "right_thigh", "left_calf", "right_calf"]
            targets += [f"{other}_{other_part}" for other_part in ("upper_arm", "forearm", "hand")]
            for b in targets:
                pairs.add(tuple(sorted((a, b))))
        for a in ("thigh", "calf", "foot"):
            for b in ("thigh", "calf", "foot"):
                pairs.add(tuple(sorted((f"{side}_{a}", f"{other}_{b}"))))
    return pairs


def region_face_ids(faces, region_ids, *, vertex_count=None):
    """Return index triples whose three vertices all belong to a mesh region.

    The vertex count defaults to the face index range. Callers with the complete
    mesh may supply its vertex count to include vertices absent from the faces.
    """
    faces = np.asarray(faces)
    region_ids = np.asarray(region_ids)
    if (faces.ndim != 2 or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer)):
        raise ValueError("Expected integer triangle indexes with shape (F, 3)")
    if region_ids.ndim != 1 or (region_ids.size and not np.issubdtype(region_ids.dtype, np.integer)):
        raise ValueError("Expected one-dimensional integer region vertex ids")
    if vertex_count is None:
        vertex_count = int(faces.max()) + 1 if faces.size else 0
    if (isinstance(vertex_count, (bool, np.bool_))
            or not isinstance(vertex_count, (int, np.integer)) or vertex_count < 0):
        raise ValueError("Expected a non-negative mesh vertex count")
    if faces.size and (faces.min() < 0 or faces.max() >= vertex_count):
        raise ValueError("Triangle vertex ids exceed the mesh")
    if not region_ids.size:
        return faces[:0]
    if region_ids.min() < 0 or region_ids.max() >= vertex_count:
        raise ValueError("Region vertex ids exceed the mesh")
    mask = np.zeros(vertex_count, dtype=bool)
    mask[region_ids] = True
    return faces[mask[faces].all(axis=1)]


def self_intersection_pairs(vertices, faces, *, vertex_regions, pairs=None):
    """Count intersecting triangle pairs in explicitly supplied mesh regions.

    Reject missing or empty checked regions. Triangles sharing a vertex are
    mesh adjacency and are excluded before the exact separating-axis test.
    """
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Expected finite mesh vertices with shape (V, 3)")
    if not isinstance(vertex_regions, Mapping) or vertex_regions is REGIONS:
        raise ValueError("Expected mesh region vertex ids, not SMPL-X joint columns")
    pairs = sorted(checked_region_pairs() if pairs is None else pairs)
    if not pairs:
        raise ValueError("Expected at least one checked region pair")
    ids = {}
    for name in sorted({name for pair in pairs for name in pair}):
        if name not in vertex_regions:
            raise ValueError(f"Missing checked vertex region: {name}")
        triangles = region_face_ids(faces, vertex_regions[name], vertex_count=len(vertices))
        if not len(triangles):
            raise ValueError(f"No complete triangles for checked vertex region: {name}")
        ids[name] = triangles
    counts = {}
    for first, second in pairs:
        a_ids, b_ids = ids[first], ids[second]
        a, b = vertices[a_ids], vertices[b_ids]
        lo_a, hi_a = a.min(axis=1), a.max(axis=1)
        lo_b, hi_b = b.min(axis=1), b.max(axis=1)
        keep_a = ((hi_a >= lo_b.min(axis=0)) & (lo_a <= hi_b.max(axis=0))).all(axis=1)
        keep_b = ((hi_b >= lo_a.min(axis=0)) & (lo_b <= hi_a.max(axis=0))).all(axis=1)
        if not keep_a.any() or not keep_b.any():
            counts[f"{first}|{second}"] = 0
            continue
        a, a_ids, lo_a, hi_a = a[keep_a], a_ids[keep_a], lo_a[keep_a], hi_a[keep_a]
        b, b_ids, lo_b, hi_b = b[keep_b], b_ids[keep_b], lo_b[keep_b], hi_b[keep_b]
        overlap = np.ones((len(a), len(b)), dtype=bool)
        for axis in range(3):
            overlap &= lo_a[:, None, axis] <= hi_b[None, :, axis] + 1e-8
            overlap &= lo_b[None, :, axis] <= hi_a[:, None, axis] + 1e-8
        i, j = np.nonzero(overlap)
        if not len(i):
            counts[f"{first}|{second}"] = 0
            continue
        shared = (a_ids[i][:, :, None] == b_ids[j][:, None, :]).any(axis=(1, 2))
        keep = ~shared
        hits = triangle_pairs_intersect(a[i][keep], b[j][keep]) if keep.any() else np.empty(0, bool)
        counts[f"{first}|{second}"] = int(hits.sum())
    return counts


def surface_clearance(points, surface):
    """Signed distance of points to a support plane, along the surface normal.

    A surface is {axis, offset, bounds}: two coordinates are bounded and the
    third is measured against the offset. Points outside the bounds are
    excluded. This is a plane distance, not a distance to the finite rectangle,
    so vertices over the footprint measure the true gap to the surface.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    axis = surface["axis"]
    gap = points[:, axis] - surface["offset"]
    inside = np.ones(len(points), dtype=bool)
    if surface.get("bounds") is not None:
        for name, bounds in surface["bounds"].items():
            index = "xyz".index(name)
            inside &= (points[:, index] >= bounds[0]) & (points[:, index] <= bounds[1])
    return {"minimum_mm": float(1000 * gap[inside].min()) if inside.any() else None,
            "inside_count": int(inside.sum()),
            "inside": inside,
            "offset_mm": gap * 1000}



def _template_array(template):
    if hasattr(template, "detach"):
        template = template.detach().cpu().numpy()
    data = np.asarray(template)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError("Expected the native SMPL-X rest template with shape (V, 3)")
    return data


def _body_regions(template):
    x, y, z = _template_array(template).T
    posterior_pelvis_and_thigh = (y > -0.73) & (y < -0.38) & (z < -0.067)
    foot = y < -1.225
    return {
        side: {
            "seat": np.flatnonzero(posterior_pelvis_and_thigh & (x * sign > 0.02)),
            "heel": np.flatnonzero(foot & (x * sign > 0.03) & (z < -0.024)),
            "forefoot": np.flatnonzero(foot & (x * sign > 0.03) & (z >= -0.024)),
        }
        for side, sign in SIDES.items()
    }


def triangle_box_hits(triangles, low, high, tolerance_m=TRIANGLE_TOLERANCE_M):
    """Count triangles meeting the box inset from every face by tolerance_m."""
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
    # The broad phase already tests the three box axes. The remaining ten
    # separating axes are the triangle normal and all edge x box-axis pairs.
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

    triangles = vertices[faces]
    midpoints = ((triangles + np.roll(triangles, -1, axis=1)) * 0.5).reshape(-1, 3)
    samples = np.concatenate([vertices, midpoints, triangles.mean(axis=1)])
    depth_by_box, counts, enclosed = {}, {}, []
    for box in chair["collision_boxes"]:
        name, low, high = box["name"], box["min"], box["max"]
        depth_by_box[name] = max(0.0, -1000 * float(box_signed_distance(samples, box).min()))
        counts[name] = triangle_box_hits(triangles, low, high)
        if not counts[name]:
            center = (np.asarray(low) + np.asarray(high)) / 2
            if abs(_mesh_winding(triangles, center)) >= 0.5:
                enclosed.append(name)

    seat = chair["seat_contact"]
    floor = chair["floor_z"]
    seat_minimum, foot_minimum = {}, {}
    for side, regions in _body_regions(rest).items():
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
        "triangle_inset_tolerance_mm": TRIANGLE_TOLERANCE_M * 1000,
        "intersecting_triangles_by_component": counts,
        "components_enclosed_by_human_mesh": enclosed,
        "sampled_penetration_mm_by_component": depth_by_box,
        "maximum_sampled_penetration_mm": max(depth_by_box.values(), default=0.),
        "seat_gap_mm": seat_minimum,
        "feet_gap_mm": foot_minimum,
        "floor_minimum_gap_mm": floor_minimum,
        "ground_penetration_mm": max(0., -floor_minimum),
    }


class ChairConstraints:
    """Differentiable sampled mesh constraints, with constants cached per device."""

    def __init__(self, chair, template):
        self.floor_z = chair["floor_z"]
        self.bounds = np.array([[box["min"], box["max"]] for box in chair["collision_boxes"]])
        self.regions = _body_regions(template)
        if not all(len(ids) for regions in self.regions.values() for ids in regions.values()):
            raise ValueError("Could not identify both seat and foot regions on this SMPL-X template")
        self.seat_min = [chair["seat_contact"][axis][0] for axis in ("x", "y")]
        self.seat_max = [chair["seat_contact"][axis][1] for axis in ("x", "y")]
        self.seat_z = chair["seat_contact"]["z"]
        self._cache = {}

    def _constants(self, vertices):
        import torch

        key = (vertices.device, vertices.dtype)
        if key not in self._cache:
            constants = {
                "bounds": vertices.new_tensor(self.bounds),
                "seat_min": vertices.new_tensor(self.seat_min),
                "seat_max": vertices.new_tensor(self.seat_max),
                "regions": {
                    side: {
                        name: torch.as_tensor(ids, dtype=torch.long, device=vertices.device)
                        for name, ids in regions.items()
                    }
                    for side, regions in self.regions.items()
                },
            }
            self._cache[key] = constants
        return self._cache[key]

    def losses(self, vertices):
        """Return squared metre terms: chair penetration, seat, soles, ground.

        Seat and sole terms target a 0.5 mm clearance to leave numerical
        room at contact. Pair ground with floor to enforce both clearance
        of the full mesh and contact of both feet.
        """
        import torch

        const = self._constants(vertices)
        low, high = const["bounds"].unbind(dim=1)
        # This quantity is positive exactly inside the solid box, where
        # the shortest distance out is the distance to its nearest face.
        points = vertices[:, None, :]
        inside_depth = torch.minimum(points - low, high - points).amin(dim=2).relu()
        collision = inside_depth.amax(dim=0).square().sum()

        contact_terms, floor_terms = [], []
        clearance = 0.0005
        for regions in const["regions"].values():
            points = vertices.index_select(0, regions["seat"])
            xy = points[:, :2]
            miss = (const["seat_min"] - xy).relu() + (xy - const["seat_max"]).relu()
            vertical = points[:, 2] - self.seat_z - clearance
            dist2 = miss.square().sum(dim=1) + vertical.square()
            contact_terms.append(torch.topk(dist2, min(3, len(dist2)), largest=False).values.mean())
            for region in ("heel", "forefoot"):
                sole = vertices.index_select(0, regions[region])[:, 2]
                floor_terms.append((sole.amin() - self.floor_z - clearance).square())
        return {
            "collision": collision,
            "contact": torch.stack(contact_terms).mean(),
            "floor": torch.stack(floor_terms).mean(),
            "ground": (self.floor_z - vertices[:, 2].amin()).relu().square(),
        }


def chair_losses(vertices, chair, template):
    """Evaluate constraints once. Reuse ChairConstraints during optimization."""
    return ChairConstraints(chair, template).losses(vertices)

