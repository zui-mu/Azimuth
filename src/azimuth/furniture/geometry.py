"""Furniture-space metres. Plane gaps are not solid penetration depths."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from azimuth.core.math import box_signed_distance
from .chair import bounds, boxes_of, parse_chair, number


@dataclass(frozen=True)
class Hit:
    status: str
    nearest: tuple | None = None
    distance: float | None = None
    gap: float | None = None
    inside_projection: bool | None = None
    normal: tuple | None = None
    triangle: int | None = None
    component: str | None = None

    @property
    def normal_valid(self):
        return self.normal is not None


def points(value):
    p = np.asarray(value)
    if p.dtype.kind not in "iuf" or p.shape[-1:] != (3,) or p.ndim not in (1, 2) or not np.isfinite(p).all():
        raise ValueError("Expected finite XYZ or N x 3")
    return p.astype(float)


@dataclass(frozen=True)
class Rectangle:
    component: str | None
    axis: int
    offset: float
    sign: int
    limits: tuple | None
    virtual: bool = False

    def query(self, p):
        p = points(p)
        if p.ndim != 1:
            raise ValueError("Rectangle expects a single point")
        q = p.copy()
        q[self.axis] = self.offset
        normal = np.eye(3)[self.axis] * self.sign
        inside = True
        if self.limits:
            axes = [i for i in range(3) if i != self.axis]
            low, high = np.array(self.limits).T
            q[axes] = np.clip(p[axes], low, high)
            inside = np.array_equal(q[axes], p[axes])
        return Hit("ok", tuple(q), float(np.linalg.norm(p-q)), float((p-q) @ normal),
                   inside, tuple(normal), component=self.component)


def rectangles(chair, doc):
    boxes = boxes_of(chair)
    if (not isinstance(doc, dict) or doc.get("schema") != "azimuth.chair_regions/1"
            or doc.get("cad") != "chair.json" or number(doc.get("floor_z")) != chair["floor_z"]
            or not isinstance(doc.get("regions"), list)):
        raise ValueError("Invalid chair region contract")
    outer = doc.get("outer_components")
    if not isinstance(outer, list) or not all(isinstance(k, str) and k in boxes for k in outer):
        raise ValueError("Unknown outer component")
    faces = {}
    for row in doc["regions"]:
        if not isinstance(row, dict):
            raise ValueError("Expected region object")
        name, component, role = (row.get(k) for k in ("name", "component", "role"))
        if not isinstance(name, str) or not name.strip() or name in faces:
            raise ValueError("Invalid region identity")
        axis, offset = row.get("axis"), number(row.get("offset"))
        if type(axis) is not int or axis not in range(3):
            raise ValueError("Invalid normal axis")
        if role == "ground":
            if axis != 2 or offset != chair["floor_z"] or component is not None or row.get("bounds") is not None:
                raise ValueError("Invalid ground plane")
            faces[name] = Rectangle(None, axis, offset, 1, None)
            continue
        if not isinstance(component, str) or component not in boxes:
            raise ValueError("Unknown component")
        lo, hi = boxes[component]
        tangent = [i for i in range(3) if i != axis]
        limits = bounds(row.get("bounds"), ["xyz"[i] for i in tangent])
        sign = 1 if offset == hi[axis] else -1 if offset == lo[axis] else 0
        side = role == "side"
        if not sign or any(a < lo[i] or b > hi[i] for i, (a, b) in zip(tangent, limits)
                           if not (side and i == 2)):
            raise ValueError("Region outside component")
        if side:
            if (axis != 0 or component != "seat" or type(doc.get("side_sign")) is not int
                    or doc["side_sign"] != sign or limits[1][0] != hi[2]):
                raise ValueError("Invalid virtual side")
        elif role == "support":
            seat = chair["seat_contact"]
            if (component != "seat" or axis != 2 or sign != 1
                    or limits != tuple(tuple(seat[k]) for k in "xy")):
                raise ValueError("Invalid seat region")
        elif role != "back" or component != "backrest" or axis not in (1, 2) or sign != 1:
            raise ValueError("Invalid back region")
        faces[name] = Rectangle(component, axis, offset, sign, limits, side)
    expected = {"seat_top": ("seat", 2), "backrest_front": ("backrest", 1),
                "backrest_top": ("backrest", 2), "floor": (None, 2), "lateral_outside": ("seat", 0)}
    if any(k not in faces or (faces[k].component, faces[k].axis) != v for k, v in expected.items()):
        raise ValueError("Missing or inconsistent legacy surface")
    return faces


def mesh(raw, flips):
    """Read indexed OBJ triangles and convex planar quads in source order."""
    vertices, faces, source, components = [], [], [], []
    obj = None
    polygon = 0
    for line in raw.decode("utf-8-sig").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        op, *args = fields
        if op == "o":
            obj = " ".join(args)
        elif op == "v":
            if len(args) != 3:
                raise ValueError("Invalid OBJ vertex")
            vertices.append([number(float(v)) for v in args])
        elif op == "f":
            indices = [int(a.split("/")[0])-1 for a in args]
            if (len(indices) not in (3, 4) or len(set(indices)) != len(indices)
                    or min(indices) < 0 or max(indices) >= len(vertices)):
                raise ValueError("Invalid OBJ polygon")
            if len(indices) == 4:
                a, b, c, d = np.array([vertices[i] for i in indices])
                normal = np.cross(b-a, c-a)
                if abs(normal @ (d-a)) > 1e-12 * np.linalg.norm(normal) or any(
                    np.cross(y-x, z-x) @ normal <= 0 for x, y, z in ((b,c,d), (c,d,a), (d,a,b))):
                    raise ValueError("Unsupported quad")
            for i in range(1, len(indices)-1):
                faces.append((indices[0], indices[i], indices[i+1]))
                source.append(polygon)
                components.append(obj)
            polygon += 1
    if not faces or len({tuple(sorted(t)) for t in faces}) != len(faces):
        raise ValueError("Missing or duplicate faces")
    v, f = np.array(vertices, dtype="<f8"), np.array(faces, dtype="<i8")
    for i in valid_ids(flips, len(f)):
        f[i] = f[i, [0, 2, 1]]
    a, b, c = v[f].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-14):
        raise ValueError("Degenerate CAD triangle")
    edges = Counter((i,j) for a,b,c in f for i,j in ((a,b),(b,c),(c,a)))
    closed = all(n == edges[j,i] == 1 for (i,j),n in edges.items())
    return v, f, tuple(source), tuple(components), normals/lengths[:,None], closed


def valid_ids(ids, n):
    if (not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < n for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid triangle index set")
    return tuple(sorted(ids))



@dataclass(frozen=True)
class Furniture:
    logical_id: str
    version: str
    cad_sha256: str
    mesh_sha256: str
    vertices: np.ndarray
    faces: np.ndarray
    source_face: tuple
    components: tuple
    normals: np.ndarray
    oriented_closed: bool
    flips: tuple
    regions: dict
    planes: dict
    ground_z: float
    chair: dict | None
    member_hashes: dict
    units: str = "m"
    frame: str = "native furniture XYZ, +Z up"

    @property
    def render_reference(self):
        """Optional authoring scene identity, never an authoritative collision mesh."""
        return self.member_hashes.get("legacy_chair_blend", self.member_hashes.get("authoring_blend"))

    @property
    def origin(self):
        return self.chair["coordinate_system"]["origin"] if self.chair else None

    def relation(self, first, second):
        a, b = set(self.regions[first]), set(self.regions[second])
        if a == b:
            return "alias"
        if a > b:
            return "contains"
        if a < b:
            return "subset"
        return "overlap" if a & b else "disjoint"

    def triangles(self, *names):
        return tuple(sorted({i for name in names for i in self.regions[name]}))

    def aliases(self, name):
        ids = self.regions[name]
        return tuple(sorted(k for k, v in self.regions.items() if v == ids))

    def box_distance(self, name, xyz, *, signed=False):
        lo, hi = boxes_of(self.chair or {"collision_boxes": []})[name]
        d = box_signed_distance(points(xyz), {"min": lo, "max": hi})
        return d if signed else np.maximum(d, 0)

    def query(self, name, xyz):
        p = points(xyz)
        if p.ndim == 2:
            return tuple(self.query(name, row) for row in p) or (Hit("no_samples"),)
        if name in self.planes:
            return self.planes[name].query(p)
        ids = self.regions.get(name)
        if not ids:
            return Hit("no_candidates")
        return self._closest(p, np.asarray(ids))

    def _closest(self, p, ids):
        # Project to each face. Outside, the finite minimum lies on an edge.
        a, b, c = self.vertices[self.faces[ids]].transpose(1, 0, 2)
        normals = self.normals[ids]
        def dot(x, y):
            return np.sum(x*y, axis=1)

        gap = dot(p-a, normals)
        projected = p - gap[:, None]*normals
        inside = np.ones(len(ids), dtype=bool)
        # Closed half-spaces. Bound roundoff in local coordinates (m), plus
        # coordinate quantization of the projected point along each inward axis.
        eps = np.finfo(np.float64).eps
        edges = []
        for start, end in ((a,b), (b,c), (c,a)):
            edge = end-start
            # mesh() rejects degenerate faces, hence every edge is nonzero.
            length = np.linalg.norm(edge, axis=1)
            inward = np.cross(normals, edge)
            delta = projected - start
            scale = np.maximum(length, np.linalg.norm(delta, axis=1))
            # Both the half-space predicate and its roundoff bound are in m².
            bound = eps * (16 * length * scale + 2 * dot(abs(inward), abs(projected)))
            inside &= dot(inward, delta) >= -bound
            t = np.clip(dot(p-start, edge)/dot(edge, edge), 0, 1)
            edges.append(start + t[:, None]*edge)
        edges = np.stack(edges)
        nearest = edges[np.linalg.norm(p-edges, axis=2).argmin(axis=0), np.arange(len(ids))]
        nearest[inside] = projected[inside]
        distances = np.linalg.norm(p-nearest, axis=1)
        # Only numerical co-minima can witness the region projection. Pick
        # a single witness for all Hit fields, even at a fold. IDs are sorted.
        tied = distances <= distances.min() * (1 + 8 * eps)
        witnesses = tied & inside
        j = np.flatnonzero(witnesses if witnesses.any() else tied)[0]
        i = int(ids[j])
        return Hit("ok", tuple(nearest[j]), float(distances[j]), float(gap[j]),
                   bool(inside[j]), tuple(normals[j]), i, self.components[i])


def load_furniture(logical_id, version, members):
    """Read only explicit (path, sha256) members supplied by orchestration."""
    def read(role):
        path, digest = members[role]
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Content mismatch: {role}")
        return data

    if not logical_id or not version:
        raise ValueError("Missing furniture identity")
    raw = read("cad_mesh")
    cad = sha256(raw).hexdigest()
    regions, planes, chair = {}, {}, None
    legacy = "collision_contract" in members
    if legacy:
        chair = parse_chair(json.loads(read("collision_contract")))
        planes = rectangles(chair, json.loads(read("collision_regions")))
        floor, flips = chair["floor_z"], []
    else:
        doc = json.loads(read("surfaces"))
        if not isinstance(doc, dict) or doc.get("units") != "m" or doc.get("cad_sha256") != cad:
            raise ValueError("Wrong CAD or units")
        floor = number(doc.get("ground_z_m"))
        flips = doc.get("oriented_flipped_indices")
    v, f, src, components, normals, closed = mesh(raw, flips)
    digest = sha256(v.tobytes() + f.tobytes()).hexdigest()
    if not legacy:
        if doc.get("mesh_sha256") != digest or not isinstance(doc.get("regions"), dict):
            raise ValueError("Wrong triangle mesh or region map")
        for name, ids in doc["regions"].items():
            if not name.strip() or not ids:
                raise ValueError("Empty region")
            regions[name] = valid_ids(ids, len(f))
    for array in (v, f, normals):
        array.flags.writeable = False
    return Furniture(logical_id, version, cad, digest, v, f, src, components, normals,
                     closed, tuple(flips), regions, planes, floor, chair,
                     {k: digest for k, (_, digest) in members.items()})
