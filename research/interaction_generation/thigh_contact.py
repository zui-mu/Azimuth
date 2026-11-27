"""Finite attached SMPL-X thigh-top counterparts for explicit palm touch."""

from dataclasses import dataclass

import igl
import numpy as np
import torch

from .fold_diagnostics import _crossing, _footprint
from .geometry import SURFACE_EPS_M
from .hand_seed import _PALM_LANDMARKS, dress_hands


THIGH_SURFACES = frozenset(("left_thigh", "right_thigh"))
THIGH_TOUCH_GAP_M = .006
THIGH_SHALLOW_M = .00125
_MAX_TOUCH_PAIR_SEPARATION_M = .055
_FOOTPRINT_EPS_M = .00001
_SIDES = ("left", "right")


@dataclass(frozen=True)
class ThighQuery:
    """Points, finite triangle distances and local outward normal coordinates."""

    distance_m: np.ndarray
    face_id: np.ndarray
    closest_m: np.ndarray
    normal: np.ndarray
    signed_normal_m: np.ndarray
    footprint: np.ndarray
    barycentric: np.ndarray


def _triangle_normals(triangles):
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return np.divide(cross, length[:, None], out=np.zeros_like(cross),
                     where=length[:, None] > 1e-14)


def _barycentric(triangles, points):
    u = triangles[:, 1] - triangles[:, 0]
    v = triangles[:, 2] - triangles[:, 0]
    w = points - triangles[:, 0]
    normal = np.cross(u, v)
    den = np.einsum("ni,ni->n", normal, normal)
    b = np.einsum("ni,ni->n", np.cross(w, v), normal) / den
    c = np.einsum("ni,ni->n", np.cross(u, w), normal) / den
    return np.column_stack((1. - b - c, b, c))


class ThighAtlas:
    """Rest-defined original skin IDs. Each query uses the actual posed triangles."""

    def __init__(self, body):
        self.faces = np.asarray(body.faces)
        rest = body.template.detach().cpu().numpy().astype(float)
        joints = body.rest_joints.detach().cpu().numpy().astype(float)
        weights = body.weights.detach().cpu().numpy()
        normals = _triangle_normals(rest[self.faces])
        centers = rest[self.faces].mean(axis=1)
        self._thigh_faces, self._palm_faces, self._palm_samples, self._hand_vertices = {}, {}, {}, {}
        for side, name in enumerate(_SIDES):
            hip, knee, wrist = 1 + side, 4 + side, 20 + side
            femur = joints[knee] - joints[hip]
            origin = rest - joints[hip]
            axial = origin @ femur / (femur @ femur)
            forward = np.array([0., 0., 1.])
            forward -= (forward @ femur / (femur @ femur)) * femur
            forward /= np.linalg.norm(forward)
            interior = (axial >= .15) & (axial <= .87) & (weights[:, hip] >= .54)
            local = (centers - joints[hip]) @ forward
            top = interior[self.faces].all(axis=1) & (normals @ forward >= .50) & (local > 0)
            ids = np.flatnonzero(top)
            if not len(ids):
                raise ValueError(f"Body has no finite {name} thigh-top atlas.")
            ids.flags.writeable = False
            self._thigh_faces[name + "_thigh"] = ids

            label = name + "_palm"
            landmarks = np.asarray(_PALM_LANDMARKS[side])
            center = rest[landmarks].mean(axis=0)
            palmar = np.linalg.svd(rest[landmarks] - center, full_matrices=False)[2][-1]
            if palmar @ (center - joints[wrist]) < 0:
                palmar = -palmar
            finger_start = 25 + 15 * side
            fingers = weights[:, finger_start:finger_start + 15].sum(axis=1)
            hand = (weights[:, wrist] + fingers) > .50
            self._hand_vertices[label] = np.flatnonzero(hand)
            signed = (rest - joints[wrist]) @ palmar
            sample = (hand & (weights[:, wrist] > fingers) & (signed >= .003)
                      & (np.linalg.norm(rest - center, axis=1) < .08))
            self._palm_samples[label] = np.union1d(landmarks, np.flatnonzero(sample))
            direction = joints[np.arange(finger_start, finger_start + 12, 3)].mean(axis=0) - joints[wrist]
            direction -= (direction @ palmar) * palmar
            direction /= np.linalg.norm(direction)
            beyond_wrist = (rest - joints[wrist]) @ direction >= .008
            pad = (hand & beyond_wrist)[self.faces].all(axis=1) & (normals @ palmar >= .18)
            self._palm_faces[label] = frozenset(np.flatnonzero(pad))

    def face_ids(self, surface):
        """Original triangle IDs in the ordering required by nearest_triangles."""
        if surface not in self._thigh_faces:
            raise ValueError(f"Unknown attached thigh surface {surface!r}.")
        return self._thigh_faces[surface]

    def nearest(self, vertices, surface, points):
        """Exact finite closest points on the relevant deformed thigh-top patch."""
        ids = self.face_ids(surface)
        return self.nearest_triangles(surface, np.asarray(vertices)[self.faces[ids]], points)

    def nearest_triangles(self, surface, triangles, points):
        """Query sparse posed triangles in the atlas face ordering."""
        face_ids = self.face_ids(surface)
        triangles = np.asarray(triangles, dtype=np.float64, order="C")
        points = np.asarray(points, dtype=np.float64, order="C")
        if (triangles.shape != (len(face_ids), 3, 3) or not np.isfinite(triangles).all()
                or points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not np.isfinite(points).all()):
            raise ValueError("Expected finite ordered thigh triangles and (N, 3) query points.")
        normals = _triangle_normals(triangles)
        usable = np.flatnonzero(np.any(normals, axis=1))
        if not len(usable):
            raise ValueError("The posed thigh-top patch is degenerate.")
        soup = triangles.reshape(-1, 3)
        cells = np.arange(len(soup), dtype=np.int64).reshape(-1, 3)
        squared, local, closest = igl.point_mesh_squared_distance(points, soup, cells[usable])
        source = usable[local]
        normal = normals[source]
        signed = np.einsum("ni,ni->n", points - closest, normal)
        footprint = squared - signed**2 <= _FOOTPRINT_EPS_M**2
        return ThighQuery(np.sqrt(np.maximum(squared, 0.)), face_ids[source], closest, normal,
                          signed, footprint, _barycentric(triangles[source], closest))

    def measure_contact(self, vertices, contact):
        """Measure positive and provisional shallow touch on the actual patch."""
        part, surface, role = (contact[k] for k in ("body_part", "surface", "role"))
        ids = np.asarray(contact["samples"])
        if (surface not in THIGH_SURFACES or part not in self._palm_samples or role != "touch"
                or ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
                or len(np.unique(ids)) != len(ids) or not np.isin(ids, self._palm_samples.get(part, [])).all()):
            raise ValueError("Attached thigh contacts require touch and unique anatomical palm samples.")
        max_gap = float(contact.get("max_gap_m", THIGH_TOUCH_GAP_M))
        if not np.isfinite(max_gap) or max_gap < 0:
            raise ValueError("Thigh touch gap must be finite and nonnegative.")
        max_gap = min(max_gap, THIGH_TOUCH_GAP_M)
        vertices = np.asarray(vertices)
        query = self.nearest(vertices, surface, vertices[ids])
        guard = self.nearest(vertices, surface, vertices[self._hand_vertices[part]])
        negative = guard.footprint & (guard.signed_normal_m < 0.)
        max_behind = float(-guard.signed_normal_m[negative].min()) if negative.any() else 0.
        # An overlap is distinct from a positive gap and requires an exact face-pair witness.
        positive = (query.footprint & (query.signed_normal_m >= -SURFACE_EPS_M)
                    & (query.distance_m <= max_gap + SURFACE_EPS_M))
        shallow = (query.footprint & (query.signed_normal_m < -SURFACE_EPS_M)
                   & (query.signed_normal_m >= -THIGH_SHALLOW_M))
        close = positive | shallow
        if max_behind > THIGH_SHALLOW_M + SURFACE_EPS_M or not close.any():
            status = "fail"
        else:
            status = "pass" if positive.any() else "uncertain"
        return dict(status=status, body_part=part, surface=surface, role=role,
                    sample_count=len(ids), close_count=int(close.sum()),
                    positive_close_count=int(positive.sum()), shallow_close_count=int(shallow.sum()),
                    requires_crossing_witness=status == "uncertain",
                    max_allowed_gap_mm=max_gap * 1000., max_hand_behind_top_mm=max_behind * 1000.,
                    min_distance_mm=float(query.distance_m.min() * 1000.),
                    p50_distance_mm=float(np.median(query.distance_m) * 1000.),
                    min_signed_normal_mm=float(query.signed_normal_m.min() * 1000.),
                    points_m=query.closest_m[close].tolist(), normals=query.normal[close].tolist(),
                    contacting_original_face_ids=query.face_id[close].tolist())

    def classify(self, vertices, pairs, contact_rows):
        """Partition exact original pairs with local evidence for declared palm touch."""
        active = []
        for row in contact_rows:
            if row["surface"] in THIGH_SURFACES and row["status"] in ("pass", "uncertain"):
                active.append((row, self._palm_faces[row["body_part"]],
                               frozenset(self.face_ids(row["surface"]))))
        vertices = np.asarray(vertices, dtype=np.float64)
        records, blocking, touched = [], [], []
        for a, b in sorted({tuple(pair) for pair in pairs}):
            pair = [int(a), int(b)]
            eligible = []
            for row, palms, thighs in active:
                if a in palms and b in thighs:
                    eligible.append((row, a, b))
                if b in palms and a in thighs:
                    eligible.append((row, b, a))
            if not eligible:
                blocking.append(pair)
                continue
            keep = False
            for row, palm, thigh in eligible:
                ids = self.faces[[palm, thigh]]
                triangles = vertices[ids]
                geom, midpoint = _crossing(*triangles)
                normals = _triangle_normals(triangles)
                oppose = float(normals[0] @ normals[1])
                depth = geom.get("max_footprint_negative_extent_mm")
                exact_coplanar = bool(geom.get("exact_hit") and geom.get("coplanar") and
                                     geom["max_negative_plane_extent_mm"] <= SURFACE_EPS_M * 1000.)
                if exact_coplanar:
                    overlap = _footprint(triangles[0], triangles[1], normals[1])
                    if len(overlap):
                        midpoint = overlap.mean(axis=0)
                        depth = 0.
                points = np.asarray(row["points_m"], dtype=float).reshape(-1, 3)
                prox = (float(np.linalg.norm(points - midpoint, axis=1).min())
                        if midpoint is not None and len(points) else None)
                accepted = bool(prox is not None and prox <= _MAX_TOUCH_PAIR_SEPARATION_M
                                and oppose <= -.35 and depth is not None
                                and depth <= THIGH_SHALLOW_M * 1000.)
                records.append(dict(pair=pair, palm_face_id=int(palm), thigh_face_id=int(thigh),
                                    original_vertex_ids=ids.tolist(), body_part=row["body_part"],
                                    surface=row["surface"], outward_normal_dot=oppose,
                                    closest_declared_touch_mm=prox * 1000. if prox is not None else None,
                                    local_penetration_bound_mm=depth,
                                    classification="thigh_touch" if accepted else "blocking", **geom))
                keep |= accepted
            (touched if keep else blocking).append(pair)
        return dict(touch_pairs=touched, blocking_pairs=blocking, records=records)


class _AttachedSeedSurfaces:
    closed = False

    def __init__(self, atlas, triangles):
        self.atlas = atlas
        self.regions = triangles

    def nearest(self, points, surface):
        return self.atlas.nearest_triangles(surface, self.regions[surface], points)


def seed_thigh_hands(body, atlas, q, t, contacts, *, observations=None, variant=0):
    """Propose analytic arm starts using only the current posed anatomy and touch graph."""
    active = [edge for edge in contacts if edge["surface"] in THIGH_SURFACES
              and edge["role"] == "touch"]
    if not active:
        return np.array(q, dtype=np.float32, copy=True)
    chosen = {edge["surface"]: atlas.faces[atlas.face_ids(edge["surface"])] for edge in active}
    ids = np.unique(np.concatenate(list(chosen.values())).ravel())
    with torch.inference_mode():
        vertices, joints = body(torch.as_tensor(q, dtype=torch.float32),
                                torch.as_tensor(t, dtype=torch.float32),
                                vertex_indices=torch.from_numpy(ids))
    vertices, joints = vertices.numpy(), joints.numpy()
    sparse = _AttachedSeedSurfaces(atlas, {key: vertices[np.searchsorted(ids, faces)]
                                          for key, faces in chosen.items()})
    updated = []
    for edge in active:
        surface = edge["surface"]
        side = int(surface == "right_thigh")
        hip, knee = joints[1 + side], joints[4 + side]
        target = hip + (.55, .68, .77)[int(variant) % 3] * (knee - hip) + [0., 0., .16]
        hit = sparse.nearest(target[None], surface)
        updated.append(dict(edge, target_xyz_m=hit.closest_m[0],
                            max_gap_m=min(float(edge.get("max_gap_m", THIGH_TOUCH_GAP_M)),
                                          THIGH_TOUCH_GAP_M)))
    return dress_hands(body, sparse, updated, observations, q, t, variant=variant)
