"""Continuous search evidence for collisions reported by the frozen checker."""

from dataclasses import dataclass

import igl
import numpy as np

from .fold_diagnostics import _footprint, _unit_normal
from .geometry import SURFACE_EPS_M


@dataclass(frozen=True)
class Penetration:
    blocked: bool
    depth: float = 0.  # metres
    extent: float = 0.  # area-weighted depth, m³ proxy, not an overlap volume


def passes_transition(before, after, *, allow_unchanged=False):
    if not after.blocked:
        return True
    if not before.blocked:
        return False
    preserved = after.depth <= before.depth+SURFACE_EPS_M and after.extent <= before.extent+1e-12
    progress = after.depth < before.depth-SURFACE_EPS_M or after.extent < before.extent-1e-12
    return preserved and (progress or allow_unchanged)


def _weighted_triangle_area(triangles):
    return np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)/2


def _vertex_weights(vertices, faces):
    return np.bincount(faces.ravel(), np.repeat(_weighted_triangle_area(vertices[faces])/3, 3),
                       minlength=len(vertices))


def _finite_overlap(first, second, normal, *, either_side=False):
    """Integrate over a finite face prism, including crossings with no inside corner."""
    patch = _footprint(first, second, normal)
    if len(patch) < 3:
        return 0., 0.
    signed = (patch-second[0])@normal
    if either_side and signed.max() < -signed.min():
        signed = -signed
    depth = max(0., -float(signed.min()))
    if depth <= SURFACE_EPS_M:
        return 0., 0.
    clipped = []
    for a, b, da, db in zip(patch, np.roll(patch, -1, axis=0), signed, np.roll(signed, -1), strict=True):
        if (da < 0) != (db < 0):
            clipped.append((a+(b-a)*(da/(da-db)), 0.))
        if db < 0:
            clipped.append((b, -db))
    if len(clipped) < 3:
        return depth, 0.
    points, depths = map(np.asarray, zip(*clipped, strict=True))
    triangles = np.stack((np.broadcast_to(points[0], points[1:-1].shape), points[1:-1], points[2:]), axis=1)
    average = (depths[0]+depths[1:-1]+depths[2:])/3
    return depth, float(_weighted_triangle_area(triangles)@average)


def cad_violation(vertices, faces, cad, receipt):
    if receipt["status"] == "pass":
        return Penetration(False)
    vertices = np.asarray(vertices, dtype=float)
    inside_body = np.asarray(receipt["inside_body_ids"], dtype=int)
    inside_cad = np.asarray(receipt["inside_cad_ids"], dtype=int)
    depth, extent = 0., 0.
    if len(inside_body):
        d = cad.nearest(vertices[inside_body]).distance_m
        depth = float(d.max())
        extent = float(_vertex_weights(vertices, faces)[inside_body]@d)
    if len(inside_cad):
        d2, _, _ = igl.point_mesh_squared_distance(cad.vertices[inside_cad], vertices, faces)
        d = np.sqrt(np.maximum(d2, 0.))
        depth = max(depth, float(d.max()))
        extent += float(_vertex_weights(cad.vertices, cad.faces)[inside_cad]@d)
    # Each crossing body face contributes at most once even at a CAD triangulation seam.
    represented = np.isin(faces, inside_body).any(axis=1)
    patches = {}
    for a, b in receipt["transverse_pairs"]:
        if represented[a]:
            continue
        d, weighted = _finite_overlap(vertices[faces[a]], cad.triangles[b], cad.normals[b])
        depth = max(depth, d)
        patches[a] = max(patches.get(a, 0.), weighted)
    return Penetration(True, depth, extent+sum(patches.values()))


def self_violation(vertices, faces, pairs):
    vertices = np.asarray(vertices, dtype=float)
    depth, patches = 0., {}
    for a, b in pairs:
        for source, target in ((a, b), (b, a)):
            first, second = vertices[faces[source]], vertices[faces[target]]
            normal = _unit_normal(second)
            if normal is not None:
                d, weighted = _finite_overlap(first, second, normal, either_side=True)
                depth = max(depth, d)
                patches[source] = max(patches.get(source, 0.), weighted)
    return Penetration(bool(len(pairs)), depth, sum(patches.values()))


def bearing_lift(vertices, cad, contacts):
    """Suggest an outward translation only when all supports share a horizontal face."""
    supports = [edge for edge in contacts if edge["role"] == "support"]
    surfaces = {edge["surface"] for edge in supports}
    if len(surfaces) != 1 or surfaces == {"ground"}:
        return None
    points = vertices[np.concatenate([np.asarray(edge["samples"], dtype=int) for edge in supports])]
    query = cad.nearest(points, next(iter(surfaces)))
    heights = query.closest_m[:, 2]
    if np.ptp(heights) > 1e-5 or np.min(query.normal[:, 2]) < .9999:
        return None
    deepest = float((heights-points[:, 2]).max())
    return np.array([0., 0., deepest+.002]) if deepest > .002 else None
