"""Partition unlabelled metric furniture into finite original-triangle regions."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import igl
import numpy as np
from rtree import index

from .geometry import OriginalMesh, _mesh_arrays, self_crossings


@dataclass(frozen=True)
class BodyReference:
    """Sizes of the target body in metres, for preliminary affordance screening."""

    stature_m: float = 1.70
    hip_width_m: float = .34
    palm_width_m: float = .08
    reach_m: float = .72

    def __post_init__(self):
        sizes = np.array([self.stature_m, self.hip_width_m, self.palm_width_m, self.reach_m])
        if not np.isfinite(sizes).all() or np.any(sizes <= 0):
            raise ValueError("Body reference sizes must be finite, positive metres.")


def _frame(up, forward):
    up, forward = np.array(up, dtype=float), np.array(forward, dtype=float)
    if up.shape != (3,) or forward.shape != (3,) or not np.isfinite([up, forward]).all():
        raise ValueError("Expected finite three-dimensional up and forward vectors.")
    if (up_length := np.linalg.norm(up)) <= 1e-12:
        raise ValueError("Expected a nonzero up vector.")
    up /= up_length
    forward -= (forward @ up) * up
    if (forward_length := np.linalg.norm(forward)) <= 1e-12:
        raise ValueError("Forward must have a component perpendicular to up.")
    forward /= forward_length
    return np.column_stack((np.cross(forward, up), forward, up))


def _mesh_digest(vertices, faces):
    return sha256(vertices.astype("<f8").tobytes() + faces.astype("<i8").tobytes()).hexdigest()


def _pinched_vertices(faces, adjacency):
    """An edge-manifold surface can still have disconnected fans at a vertex."""
    incident = defaultdict(set)
    for face_id, triangle in enumerate(faces.tolist()):
        for vertex in triangle:
            incident[vertex].add(face_id)
    count = 0
    for fan in incident.values():
        todo = [fan.pop()]
        while todo:
            for neighbor, _ in adjacency[todo.pop()]:
                if neighbor in fan:
                    fan.remove(neighbor)
                    todo.append(neighbor)
        count += bool(fan)
    return count


def _oriented_topology(vertices, faces, degenerate):
    """Resolve shared-edge winding and orient each independent solid shell."""
    owners = defaultdict(list)
    for face_id, triangle in enumerate(faces.tolist()):
        for a, b in zip(triangle, triangle[1:] + triangle[:1], strict=True):
            owners[min(a, b), max(a, b)].append((face_id, 1 if a < b else -1))
    adjacency = [[] for _ in faces]
    open_edges = nonmanifold_edges = 0
    for edge_owners in owners.values():
        if len(edge_owners) == 2:
            (a, a_direction), (b, b_direction) = edge_owners
            sign = -a_direction * b_direction
            adjacency[a].append((b, sign))
            adjacency[b].append((a, sign))
        elif len(edge_owners) == 1:
            open_edges += 1
        else:
            nonmanifold_edges += 1

    winding = np.zeros(len(faces), dtype=np.int8)
    shells = []
    inconsistent = False
    zero_volume = 0
    for start in range(len(faces)):
        if winding[start]:
            continue
        winding[start] = 1
        shell, todo = [], [start]
        while todo:
            current = todo.pop()
            shell.append(current)
            for neighbor, sign in adjacency[current]:
                target = winding[current] * sign
                if winding[neighbor] == 0:
                    winding[neighbor] = target
                    todo.append(neighbor)
                elif winding[neighbor] != target:
                    inconsistent = True
        shell = np.array(shell)
        shells.append(shell)
        triangles = vertices[faces[shell]]
        triangles -= triangles[0, 0].copy()
        volume = np.einsum("ij,ij->i", triangles[:, 0],
                           np.cross(triangles[:, 1], triangles[:, 2])) @ winding[shell] / 6
        if abs(volume) <= 1e-12:
            zero_volume += 1
        if volume < 0 and not (open_edges or nonmanifold_edges):
            winding[shell] *= -1

    problems = {
        "open_edges": open_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "degenerate_faces": int(degenerate.sum()),
        "inconsistent_winding": inconsistent,
        "zero_volume_shells": zero_volume,
    }
    problems["pinched_vertices"] = _pinched_vertices(faces, adjacency) if not any(problems.values()) else 0
    topology = {"closed": not any(problems.values()), "shells": len(shells), **problems,
                "winding_repaired": bool(np.any(winding < 0))}
    return adjacency, winding, shells, topology


def _solid_diagnostics(vertices, faces, shells, topology):
    if not topology["closed"]:
        return
    surface_hits = self_crossings(vertices, faces, bulk=True)
    topology["nonadjacent_intersections"] = surface_hits["count"]
    # Nested shells can mean a cavity or an overlapping component. Raw winding
    # alone is insufficient after repair, so this version does not bind them.
    nested = 0
    extents = []
    for shell in shells:
        points = vertices[faces[shell]]
        extents.append((points.min(axis=(0, 1)), points.max(axis=(0, 1))))
    for shell_index, shell in enumerate(shells):
        sample = vertices[faces[shell[0], 0]]
        for other_index, (low, high) in enumerate(extents):
            if other_index == shell_index:
                continue
            if np.all((low < sample) & (sample < high)):
                winding = igl.winding_number(vertices, faces[shells[other_index]], sample.reshape(1, 3))
                nested += int(abs(winding[0]) > .5)
    topology["nested_shells"] = nested


def _patch_components(adjacency, centers, normals, valid, height_tolerance):
    """Merge across actual edges with compatible local orientation and elevation."""
    alignment = np.cos(np.deg2rad(12))
    top_limit = np.cos(np.deg2rad(22))
    vertical_limit = np.sin(np.deg2rad(22))
    orientation = np.full(len(normals), "angled", dtype="<U8")
    orientation[normals[:, 2] >= top_limit] = "top"
    orientation[normals[:, 2] <= -top_limit] = "bottom"
    orientation[np.abs(normals[:, 2]) <= vertical_limit] = "vertical"
    seen = ~valid.copy()
    for root in np.flatnonzero(valid):
        if seen[root]:
            continue
        seen[root] = True
        members, todo = [], [root]
        while todo:
            current = todo.pop()
            members.append(current)
            for neighbor, _ in adjacency[current]:
                if seen[neighbor] or orientation[neighbor] != orientation[root]:
                    continue
                normal = normals[neighbor]
                delta = centers[neighbor] - centers[current]
                if (normal @ normals[current] >= alignment and normal @ normals[root] >= alignment
                        and abs(delta @ normal) <= height_tolerance
                        and abs(delta @ normals[current]) <= height_tolerance):
                    seen[neighbor] = True
                    todo.append(neighbor)
        yield np.array(sorted(members)), str(orientation[root])


class _UpperClearance:
    """Index actual projected triangles and intersect vertical sample rays."""

    def __init__(self, triangles):
        self.triangles = triangles
        projected = triangles[:, :, :2]
        edges = projected[:, 1:] - projected[:, :1]
        u, v = edges[:, 0], edges[:, 1]
        determinants = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        self.inverse = np.zeros((len(triangles), 2, 2))
        active = np.flatnonzero(np.abs(determinants) > 1e-14)
        self.inverse[active] = np.stack((v[active, 1], -v[active, 0],
                                         -u[active, 1], u[active, 0]), axis=1).reshape(-1, 2, 2)
        self.inverse[active] /= determinants[active, None, None]
        bounds = np.column_stack((projected.min(axis=1), projected.max(axis=1)))
        self.index = index.Index()
        for face_id in active:
            self.index.insert(int(face_id), bounds[face_id])

    def above(self, point):
        x, y, z = point
        ids = np.fromiter(self.index.intersection((x, y, x, y)), dtype=np.int64)
        triangles = self.triangles[ids]
        barycentric = np.einsum("ijk,ik->ij", self.inverse[ids], point[:2] - triangles[:, 0, :2])
        on_triangle = (barycentric >= -1e-9).all(axis=1) & (barycentric.sum(axis=1) <= 1 + 1e-9)
        heights = triangles[:, 0, 2] + np.einsum(
            "ij,ij->i", barycentric, triangles[:, 1:, 2] - triangles[:, :1, 2])
        return float(min(heights[on_triangle & (heights > z + 1e-7)] - z, default=np.inf))

    def samples(self, ids, projected_areas):
        count = 48
        cumulative = np.cumsum(projected_areas)
        chosen = np.searchsorted(cumulative, cumulative[-1] * (np.arange(count) + .5) / count)
        i = np.arange(1, count + 1)
        # An area-stratified sample of source triangles with interior barycentric points.
        u, v = np.sqrt((i * .61803398875) % 1), (i * .41421356237) % 1
        points = np.einsum("ij,ijk->ik", np.column_stack((1 - u, u * (1 - v), u * v)),
                           self.triangles[ids[chosen]])
        return np.array([self.above(point) for point in points])


def _boundary(ids, faces, canonical_faces, triangles, normals):
    edges = defaultdict(list)
    for face_id in ids:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted(canonical_faces[face_id, [a, b]].tolist()))
            edges[key].append((face_id, a, b))
    exact = []
    for uses in edges.values():
        if len(uses) != 1:
            continue
        face_id, a, b = uses[0]
        edge = triangles[face_id, b] - triangles[face_id, a]
        outward = np.cross(edge / np.linalg.norm(edge), normals[face_id])
        exact.append({"edge": faces[face_id, [a, b]].tolist(), "face_id": int(face_id),
                      "face_normal": normals[face_id].tolist(), "outward_tangent_normal": outward.tolist()})
    return exact


def _classify(patches, body):
    stature, hip, palm, reach = body.stature_m, body.hip_width_m, body.palm_width_m, body.reach_m
    seats, backs, tops, rails = [], [], [], []
    for patch in patches:
        width, depth, height_span = patch["span_m"]
        elevation = patch["height_m"]
        if patch["orientation"] == "vertical" and patch["normal_in_frame"][1] >= .70:
            if width >= .65 * hip and height_span >= .07 * stature:
                backs.append(patch)
        if patch["orientation"] != "top":
            continue
        tops.append(patch)
        area = patch["effective_support_area_m2"]
        if (.14 * stature <= elevation <= .38 * stature and width >= .88 * hip
                and depth >= .60 * hip and area >= .48 * hip**2):
            seats.append(patch)
        if (.38 * stature < elevation <= min(.72 * stature, .48 * stature + .60 * reach)
                and min(width, depth) >= 2 * palm and area >= .54 * hip**2):
            patch["semantic"] = "tabletop"
        if (.35 * palm <= width <= 1.65 * palm and depth >= 1.5 * palm
                and area >= .8 * palm**2):
            rails.append(patch)

    for seat in seats:
        low, high = seat["bounds_in_frame_m"]
        cx, cy, z = seat["center_in_frame_m"]
        associated_backs = []
        for back in backs:
            blo, bhi = back["bounds_in_frame_m"]
            _, by, _ = back["center_in_frame_m"]
            overlap = min(high[0], bhi[0]) - max(low[0], blo[0])
            if (overlap >= .53 * hip and low[1] - .22 * hip <= by <= cy - .1 * hip
                    and bhi[2] >= z + .11 * stature and z - .05 <= blo[2] <= z + .55 * reach):
                back["semantic"] = "backrest"
                associated_backs.append(back)
        seat["semantic"] = "bench_top" if seat["span_m"][0] >= 1.95 * hip and not associated_backs else "seat"
        for rail in rails:
            rlo, rhi = rail["bounds_in_frame_m"]
            rx, _, rz = rail["center_in_frame_m"]
            y_overlap = min(high[1], rhi[1]) - max(low[1], rlo[1])
            x_edge = low[0] if rx < cx else high[0]
            if (.06 * stature <= rz - z <= min(.25 * stature, .56 * reach)
                    and abs(rx - cx) >= .33 * hip and abs(rx - x_edge) <= .36 * hip
                    and y_overlap >= palm):
                rail["semantic"] = "armrest"
                rail["side"] = "left" if rx < cx else "right"


def parse_surfaces(vertices, faces, *, body=BodyReference(), up=(0, 0, 1),
                   forward=(0, 1, 0), ground_m=None):
    """Return JSON-ready candidate patches, traceable to exact source triangles."""
    vertices, faces = _mesh_arrays(vertices, faces)
    basis = _frame(up, forward)
    frame_vertices = vertices @ basis
    inferred_ground = ground_m is None
    ground_m = float(frame_vertices[faces, 2].min() if inferred_ground else ground_m)
    if not np.isfinite(ground_m):
        raise ValueError("Ground height must be a finite coordinate along up.")
    frame_vertices[:, 2] -= ground_m
    canonical_vertices, seam_map = np.unique(vertices, axis=0, return_inverse=True)
    canonical_faces = seam_map[faces]
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area_twice = np.linalg.norm(cross, axis=1)
    valid = area_twice > 1e-14
    adjacency, winding, shells, topology = _oriented_topology(canonical_vertices, canonical_faces, ~valid)
    flipped = winding < 0
    oriented_faces = faces.copy()
    oriented_faces[flipped] = oriented_faces[flipped, ::-1]
    oriented_canonical = seam_map[oriented_faces]
    _solid_diagnostics(canonical_vertices, oriented_canonical, shells, topology)
    uncertain_keys = ("open_edges", "nonmanifold_edges", "pinched_vertices", "degenerate_faces", "inconsistent_winding",
                      "zero_volume_shells", "nonadjacent_intersections", "nested_shells")
    reasons = [key for key in uncertain_keys if topology.get(key)]

    normals = np.zeros_like(cross)
    normals[valid] = cross[valid] * winding[valid, None] / area_twice[valid, None]
    frame_normals = normals @ basis
    frame_triangles = frame_vertices[oriented_faces]
    oriented_triangles = vertices[oriented_faces]
    centers = frame_triangles.mean(axis=1)
    upper_clearance = _UpperClearance(frame_triangles)
    patches = []
    height_tolerance = .006 * body.stature_m
    for ids, orientation in _patch_components(adjacency, centers, frame_normals, valid, height_tolerance):
        area = area_twice[ids] * .5
        normal = area @ normals[ids]
        normal /= np.linalg.norm(normal)
        frame_normal = normal @ basis
        center = np.average(centers[ids], axis=0, weights=area)
        points = frame_triangles[ids].reshape(-1, 3)
        low, high = points.min(axis=0), points.max(axis=0)
        boundary = _boundary(ids, oriented_faces, oriented_canonical, oriented_triangles, normals)
        projected = area * np.maximum(0, frame_normals[ids, 2])
        required = (.24 if center[2] <= .38 * body.stature_m else .08) * body.stature_m
        clearance = upper_clearance.samples(ids, projected) if orientation == "top" else np.array([])
        clear_fraction = float(np.mean(clearance >= required)) if len(clearance) else None
        min_clearance = float(clearance.min()) if len(clearance) and np.isfinite(clearance.min()) else None
        patches.append({
            "id": f"surface_{int(ids[0]):06d}", "face_ids": ids.tolist(),
            "orientation": orientation, "semantic": None, "area_m2": float(area.sum()),
            "height_m": float(center[2]), "center_in_frame_m": center.tolist(),
            "bounds_in_frame_m": [low.tolist(), high.tolist()], "span_m": (high - low).tolist(),
            "normal": normal.tolist(), "normal_in_frame": frame_normal.tolist(),
            "face_normals": normals[ids].tolist(),
            "boundary_edges": [edge["edge"] for edge in boundary], "boundary": boundary,
            "projected_support_area_m2": float(projected.sum()),
            "effective_support_area_m2": float(projected.sum() * (clear_fraction or 0)),
            "clearance_required_m": float(required) if len(clearance) else None,
            "clearance_samples": len(clearance), "clear_fraction": clear_fraction,
            "min_clearance_m": min_clearance,
        })

    # Height bands describe disjoint patches without fusing their footprints.
    band, start = -1, -np.inf
    for patch in sorted(patches, key=lambda item: item["height_m"]):
        if patch["height_m"] - start > .02 * body.stature_m:
            band += 1
            start = patch["height_m"]
        patch["height_band"] = band
    _classify(patches, body)
    regions = {}
    by_semantic = defaultdict(list)
    aliases = {"bench_top": ("bench_surface",), "tabletop": ("table_top", "work_surface")}
    if not reasons:
        by_semantic["floor"] = ["ground"]
        for patch in patches:
            semantic, name = patch["semantic"], patch["id"]
            if semantic is None:
                continue
            regions[name] = patch["face_ids"]
            labels = list((semantic, *aliases.get(semantic, ())))
            if semantic == "armrest":
                labels.append(f"{patch['side']}_armrest")
            for label in labels:
                by_semantic[label].append(name)
    return {
        "status": "uncertain" if reasons else "confirmed", "uncertainty": reasons, "topology": topology,
        "body_reference": vars(body).copy(),
        "source_mesh_sha256": _mesh_digest(vertices, faces), "flipped_face_ids": np.flatnonzero(flipped).tolist(),
        "frame": {"right": basis[:, 0].tolist(), "forward": basis[:, 1].tolist(), "up": basis[:, 2].tolist(),
                  "ground_m": ground_m, "ground_inferred": inferred_ground},
        "patches": patches, "regions": regions, "semantic_regions": dict(by_semantic),
    }


def bind_surface_regions(vertices, faces, parsed):
    """Bind a confirmed parse to the same CAD in the frozen solver's frame."""
    vertices, faces = _mesh_arrays(vertices, faces)
    if parsed["status"] != "confirmed":
        raise ValueError(f"Cannot bind uncertain CAD: {parsed['uncertainty']}.")
    if parsed["source_mesh_sha256"] != _mesh_digest(vertices, faces):
        raise ValueError("Surface parse belongs to a different original CAD.")
    frame = parsed["frame"]
    expected_axes = [[0, 0, 1], [0, 1, 0]]
    if abs(frame["ground_m"]) > 1e-9 or not np.allclose(
            [frame["up"], frame["forward"]], expected_axes, atol=1e-9, rtol=0):
        raise ValueError("Node B requires registered +Z up, +Y forward and ground at z=0.")
    flipped = np.asarray(parsed["flipped_face_ids"], dtype=np.int64)
    faces[flipped] = faces[flipped, ::-1]
    unique, first, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    if len(unique) != len(vertices):
        faces = first[inverse[faces]]
    return OriginalMesh(vertices, faces, parsed["regions"]), parsed["semantic_regions"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Triangulated OBJ or NPZ with vertices and faces arrays")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output path")
    parser.add_argument("--up", type=float, nargs=3, default=(0, 0, 1))
    parser.add_argument("--forward", type=float, nargs=3, default=(0, 1, 0))
    parser.add_argument("--ground-m", type=float)
    for option, value in vars(BodyReference()).items():
        parser.add_argument("--" + option.replace("_", "-"), type=float, default=value)
    args = parser.parse_args()
    if args.mesh.suffix.lower() == ".npz":
        with np.load(args.mesh) as mesh:
            vertices, faces = mesh["vertices"], mesh["faces"]
    elif args.mesh.suffix.lower() == ".obj":
        from .node_b import read_triangular_obj
        vertices, faces = read_triangular_obj(args.mesh)
    else:
        parser.error("Expected a triangulated OBJ or NPZ file.")
    body = BodyReference(**{key: getattr(args, key) for key in vars(BodyReference())})
    result = parse_surfaces(vertices, faces, body=body, up=args.up,
                            forward=args.forward, ground_m=args.ground_m)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
        destination.write("\n")


if __name__ == "__main__":
    main()
