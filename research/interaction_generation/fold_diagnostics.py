"""Opt-in classification of exact SMPL-X self-crossings with local fold evidence.

Only the shoulder skin transition has a positive articulation control. All other
regions, including feet and toes, remain blocking. This does not change CAD or
static-acceptance checks.
"""

from collections import OrderedDict

import igl
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .geometry import SURFACE_EPS_M, _in_face_interior, _mesh_arrays


_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "jaw", "left_eye", "right_eye",
)

# Metres internally. The positive controls are one-edge skin folds. The
# 0.75–1.5 mm analytical bracket and the isolated shoulder sweep distinguish
# shallow excursions from the deeper cases. Keep the 1.25 mm local cap separate
# from the larger full-plane straddle cap and the extent of the crossing line.
_SHALLOW_LOCAL_M = 0.00125
_FULL_PLANE_STRADDLE_M = 0.004
_MAX_SEGMENT_M = 0.015
_MAX_REST_EDGE_M = 0.015
_MAX_REST_MIDPOINT_PATH_M = 0.032
_MIN_SHOULDER_VERTEX_WEIGHT = 0.10
_MIN_NEIGHBORHOOD_VERTEX_WEIGHT = 0.80
_MAX_SHOULDER_RADIUS_IN_COLLAR_LENGTHS = 0.90
_MIN_REST_NORMAL_DOT = 0.50
_REST_SOURCE_CACHE_SIZE = 128


def _as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _mm(value):
    return float(value * 1000) if np.isfinite(value) else None


def _unit_normal(triangle):
    first, second = triangle[1:] - triangle[0]
    normal = np.cross(first, second)
    length = np.linalg.norm(normal)
    return normal / length if length > 1e-14 else None


def _footprint(first, second, normal):
    """Clip first to the normal prism of the second finite triangle."""
    polygon = list(first)
    for start, end in zip(second, np.roll(second, -1, axis=0)):
        inward = np.cross(normal, end - start)
        clipped = []
        for p, q in zip(polygon, polygon[1:] + polygon[:1]):
            a, b = (p - start) @ inward, (q - start) @ inward
            if (a >= 0) != (b >= 0):
                clipped.append(p + (a / (a - b)) * (q - p))
            if b >= 0:
                clipped.append(q)
        polygon = clipped
        if not polygon:
            return np.empty((0, 3))
    return np.asarray(polygon)


def _plane_extents(distances):
    neg = max(0., -float(distances.min()))
    pos = max(0., float(distances.max()))
    return neg, pos, min(neg, pos)


def _direction(first, second, normal):
    signed = (first - second[0]) @ normal
    distances_sq, _, _ = igl.point_mesh_squared_distance(
        first, second, np.array([[0, 1, 2]], dtype=np.int64))
    negative, positive, straddle = _plane_extents(signed)
    clip = _footprint(first, second, normal)
    local_negative, local_positive, local_straddle = (
        _plane_extents((clip - second[0]) @ normal) if len(clip) else (None, None, None))
    return {
        "signed_vertex_distances_mm": (signed * 1000).tolist(),
        "vertex_to_finite_triangle_mm": (np.sqrt(np.maximum(0., distances_sq)) * 1000).tolist(),
        "negative_extent_mm": _mm(negative),
        "positive_extent_mm": _mm(positive),
        "straddle_mm": _mm(straddle),
        "footprint_negative_extent_mm": _mm(local_negative) if len(clip) else None,
        "footprint_positive_extent_mm": _mm(local_positive) if len(clip) else None,
        "footprint_straddle_mm": _mm(local_straddle) if len(clip) else None,
    }


def _crossing(first, second):
    normals = _unit_normal(first), _unit_normal(second)
    if any(normal is None for normal in normals):
        return {"exact_transverse_crossing": False, "exact_triangle_pair_distance_mm": None}, None
    hit, coplanar, source, target = igl.tri_tri_intersection_test_3d(
        *(point.reshape(1, 3) for point in (*first, *second)))
    a_on_b = _direction(first, second, normals[1])
    b_on_a = _direction(second, first, normals[0])
    evidence = {
        "exact_hit": bool(hit),
        "coplanar": bool(coplanar),
        "exact_triangle_pair_distance_mm": 0. if hit else None,
        "triangle_a_on_triangle_b": a_on_b,
        "triangle_b_on_triangle_a": b_on_a,
        "max_negative_plane_extent_mm": max(a_on_b["negative_extent_mm"], b_on_a["negative_extent_mm"]),
        "max_plane_straddle_mm": max(a_on_b["straddle_mm"], b_on_a["straddle_mm"]),
        "max_footprint_negative_extent_mm": None,
        "max_footprint_straddle_mm": None,
        "exact_cross_segment_mm": None,
        "exact_transverse_crossing": False,
    }
    if not hit or coplanar:
        return evidence, None
    source, target = source.reshape(3), target.reshape(3)
    middle = (source + target) / 2.
    segment = np.linalg.norm(target - source)
    transverse = (segment > SURFACE_EPS_M and _in_face_interior(first, middle)
                  and _in_face_interior(second, middle))
    evidence.update(exact_transverse_crossing=bool(transverse), exact_cross_segment_mm=_mm(segment),
                    posed_source_m=source.tolist(), posed_target_m=target.tolist())
    for key in ("negative_extent_mm", "straddle_mm"):
        local = [direction["footprint_" + key] for direction in (a_on_b, b_on_a)]
        if all(value is not None for value in local):
            evidence["max_footprint_" + key] = max(local)
    return evidence, middle if transverse else None


def _to_rest(triangle, rest, point):
    tail = np.linalg.lstsq((triangle[1:] - triangle[0]).T, point - triangle[0], rcond=None)[0]
    return rest[0] + tail @ (rest[1:] - rest[0])


def _edge_graph(vertices, faces):
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    ends = np.concatenate((edges, edges[:, ::-1]))
    lengths = np.linalg.norm(vertices[ends[:, 0]] - vertices[ends[:, 1]], axis=1)
    return csr_matrix((lengths, ends.T), shape=(len(vertices), len(vertices)))


class FoldClassifier:
    """Classify supplied pairs of original face IDs after exact self-intersection.

    The body supplies faces, a same-shape rest template, LBS weights and rest
    joints with SMPL-X indexing. The posed vertices must retain the same IDs
    and winding. Depth fields are oriented triangle-plane excursions, with
    separate finite-footprint measurements. They are not volumetric depths.
    """

    def __init__(self, body):
        self._rest, self._faces = _mesh_arrays(_as_numpy(body.template), body.faces)
        self._weights = np.asarray(_as_numpy(body.weights), dtype=np.float64).copy()
        self._joints = np.asarray(_as_numpy(body.rest_joints), dtype=np.float64).copy()
        if (self._weights.shape != (len(self._rest), 55) or self._joints.shape != (55, 3)
                or not np.isfinite(self._weights).all() or not np.isfinite(self._joints).all()):
            raise ValueError("Expected same-shape SMPL-X rest joints and skin weights.")
        self._labels = self._weights[self._faces].sum(axis=1).argmax(axis=1)
        self._graph = _edge_graph(self._rest, self._faces)
        self._rest_source_cache = OrderedDict()

    def _neighborhood(self, labels):
        for collar, shoulder in ((13, 16), (14, 17)):
            if shoulder in labels and set(labels) <= {9, collar, shoulder}:
                return collar, shoulder
        return None

    def _rest_distances_from(self, vertex_id):
        # Distances depend only on the rest mesh. Reuse them across pairs and poses.
        vertex_id = int(vertex_id)
        data = self._rest_source_cache.get(vertex_id)
        if data is None:
            data = (dijkstra(self._graph, indices=vertex_id),
                    dijkstra(self._graph, indices=vertex_id, unweighted=True))
            if len(self._rest_source_cache) >= _REST_SOURCE_CACHE_SIZE:
                self._rest_source_cache.popitem(last=False)
            self._rest_source_cache[vertex_id] = data
        else:
            self._rest_source_cache.move_to_end(vertex_id)
        return data

    def _rest_route(self, original_ids, rest_triangles, posed_triangles, crossing_midpoint):
        starts, ends = original_ids
        routes = [self._rest_distances_from(vertex_id) for vertex_id in starts]
        lengths = np.array([weighted[ends] for weighted, _ in routes])
        hops = np.array([unweighted[ends] for _, unweighted in routes])
        data = {
            "rest_min_edge_path_mm": _mm(lengths.min()),
            "rest_min_edge_hops": int(hops.min()) if np.isfinite(hops.min()) else None,
            "rest_cross_midpoint_edge_path_upper_mm": None,
            "rest_cross_midpoint_chord_mm": None,
        }
        if crossing_midpoint is None:
            return data, None
        points = np.array([_to_rest(posed, rest, crossing_midpoint)
                           for posed, rest in zip(posed_triangles, rest_triangles)])
        offsets = np.linalg.norm(rest_triangles - points[:, None, :], axis=2)
        data.update(rest_cross_midpoint_edge_path_upper_mm=_mm(
            (lengths + offsets[0, :, None] + offsets[1, None, :]).min()),
            rest_cross_midpoint_chord_mm=_mm(np.linalg.norm(points[0] - points[1])))
        return data, points

    def _record(self, posed, pair):
        face_ids = list(pair)
        ids = self._faces[face_ids]
        labels = self._labels[face_ids].tolist()
        weights = self._weights[ids]
        joint_names = [_JOINT_NAMES[label] if label < len(_JOINT_NAMES) else f"joint_{label}"
                       for label in labels]
        rest, triangles = self._rest[ids], posed[ids]
        evidence, midpoint = _crossing(*triangles)
        route, rest_points = self._rest_route(ids, rest, triangles, midpoint)
        rest_normals = tuple(_unit_normal(tri) for tri in rest)
        rest_dot = (float(rest_normals[0] @ rest_normals[1])
                    if all(x is not None for x in rest_normals) else None)
        rest_hit = (bool(igl.tri_tri_intersection_test_3d(
            *(p.reshape(1, 3) for p in (*rest[0], *rest[1])))[0])
                    if rest_dot is not None else None)
        neighborhood = self._neighborhood(labels)
        row = dict(face_ids=face_ids, original_vertex_ids=ids.tolist(),
                   dominant_joint_ids=labels, dominant_joint_names=joint_names,
                   anatomical_vertex_joint_ids=weights.argmax(axis=2).tolist(),
                   rest_crossing_detected=rest_hit, rest_normal_dot=rest_dot,
                   joint_neighborhood=None, **route, **evidence)
        reasons = []
        if midpoint is None or np.intersect1d(ids[0], ids[1]).size:
            reasons.append("unconfirmed_transverse_crossing")
        if (route["rest_min_edge_hops"] != 1 or route["rest_min_edge_path_mm"] is None
                or route["rest_min_edge_path_mm"] > _mm(_MAX_REST_EDGE_M)
                or route["rest_cross_midpoint_edge_path_upper_mm"] is None
                or route["rest_cross_midpoint_edge_path_upper_mm"] > _mm(_MAX_REST_MIDPOINT_PATH_M)):
            reasons.append("rest_tissue_path_exceeds_limit")
        if rest_hit is not False or rest_dot is None or rest_dot < _MIN_REST_NORMAL_DOT:
            reasons.append("unconfirmed_rest_skin_transition")
        if neighborhood is None:
            reasons.append("unvalidated_joint_neighborhood")
        else:
            collar, shoulder = neighborhood
            collar_length = np.linalg.norm(self._joints[collar] - self._joints[shoulder])
            # Check the actual crossing points on both rest triangles, not face-label proximity.
            radii = (np.linalg.norm(rest_points - self._joints[shoulder], axis=1)
                     if rest_points is not None else None)
            joint_min = float(weights[:, :, shoulder].min())
            group_min = float(weights[:, :, [9, collar, shoulder]].sum(axis=2).min())
            row.update(joint_neighborhood=_JOINT_NAMES[shoulder],
                       rest_cross_midpoint_radius_mm=(radii * 1000).tolist() if radii is not None else None,
                       collar_to_shoulder_length_mm=_mm(collar_length),
                       min_shoulder_vertex_weight=joint_min, min_neighborhood_vertex_weight=group_min)
            if (collar_length <= SURFACE_EPS_M or radii is None
                    or radii.max() > _MAX_SHOULDER_RADIUS_IN_COLLAR_LENGTHS * collar_length
                    or joint_min < _MIN_SHOULDER_VERTEX_WEIGHT
                    or group_min < _MIN_NEIGHBORHOOD_VERTEX_WEIGHT):
                reasons.append("unconfirmed_same_shoulder_skin_weights_and_radius")
        if midpoint is not None:
            footprint = evidence["max_footprint_negative_extent_mm"]
            if footprint is None or footprint > _mm(_SHALLOW_LOCAL_M):
                reasons.append("local_negative_extent_exceeds_limit")
            if evidence["max_plane_straddle_mm"] > _mm(_FULL_PLANE_STRADDLE_M):
                reasons.append("plane_straddle_exceeds_limit")
            if evidence["exact_cross_segment_mm"] > _mm(_MAX_SEGMENT_M):
                reasons.append("cross_segment_exceeds_limit")
        row.update(classification="blocking" if reasons else "fold", blocking_reasons=reasons)
        return row

    def classify(self, vertices, pairs, *, exhaustive=True):
        """Return sorted, unique face pairs and audit records for every supplied pair."""
        posed = np.asarray(_as_numpy(vertices), dtype=np.float64)
        if posed.shape != self._rest.shape or not np.isfinite(posed).all():
            raise ValueError("Expected finite posed vertices with original rest vertex indexing.")
        ordered = set()
        for pair in pairs:
            pair = np.asarray(pair)
            if pair.shape != (2,) or pair.dtype.kind not in "iu":
                raise ValueError("Self-crossing pairs must contain two original face IDs.")
            a, b = sorted(map(int, pair))
            if not 0 <= a < b < len(self._faces):
                raise ValueError("Self-crossing pair has invalid original face IDs.")
            ordered.add((a, b))
        records = []
        for pair in sorted(ordered):
            labels = self._labels[list(pair)].tolist()
            if not exhaustive and self._neighborhood(labels) is None:
                records.append(dict(face_ids=list(pair), dominant_joint_ids=labels, classification="blocking",
                                    blocking_reasons=["unvalidated_joint_neighborhood"]))
            else:
                records.append(self._record(posed, pair))
        return {
            "fold_pairs": [row["face_ids"] for row in records if row["classification"] == "fold"],
            "blocking_pairs": [row["face_ids"] for row in records if row["classification"] == "blocking"],
            "records": records,
        }
