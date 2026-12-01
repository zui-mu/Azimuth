"""P5 product-only allowance for bounded overlap at declared original mesh patches."""
from dataclasses import dataclass

import igl
import numpy as np

from .fold_diagnostics import _footprint
from .geometry import SURFACE_EPS_M, OriginalMesh, _mesh_arrays


@dataclass(frozen=True)
class OverlapPolicy:
    """Limits per declared patch in m, m² and m³. All caps are explicit."""

    max_depth_m: float
    max_area_m2: float
    max_volume_m3: float

    def __post_init__(self):
        limits = (self.max_depth_m, self.max_area_m2, self.max_volume_m3)
        if not np.isfinite(limits).all() or min(limits) <= 0 or self.max_depth_m > .003:
            raise ValueError("Overlap caps must be positive and finite, with depth at most 3 mm.")


def _ids(values, size):
    ids = np.asarray(values)
    if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0 or ids.max() >= size or len(np.unique(ids)) != len(ids)):
        raise ValueError("Expected unique original mesh indices within range.")
    return ids


def _negative_polygon(triangle, signed):
    polygon = []
    for i, b in enumerate(signed):
        a = signed[i - 1]
        if (a < 0) != (b < 0):
            polygon.append(triangle[i - 1] + a / (a - b) * (triangle[i] - triangle[i - 1]))
        if b <= 0:
            polygon.append(triangle[i])
    return np.asarray(polygon).reshape(-1, 3)


def _area_vectors(polygon):
    edges = polygon[1:] - polygon[0]
    return np.cross(edges[:-1], edges[1:]) * .5


def _connected_to_crossings(affected, crossing_faces, faces):
    """Every intrusive fragment must be connected to a witnessed entry surface."""
    pending = set(affected) - crossing_faces
    reached = set(faces[list(crossing_faces)].ravel())
    while pending:
        adjacent = {face for face in pending if reached.intersection(faces[face])}
        if not adjacent:
            return False
        pending -= adjacent
        reached.update(faces[list(adjacent)].ravel())
    return True


def _scope_contacts(contacts, faces, num_vertices, cad):
    scopes = {}
    regions = cad.regions
    for index, edge in enumerate(contacts):
        surface = edge["surface"]
        if edge["role"] not in {"support", "touch"} or surface not in regions:
            continue
        samples = _ids(edge["samples"], num_vertices)
        explicit = edge.get("body_face_ids")
        body = (_ids(explicit, len(faces)) if explicit is not None else
                np.flatnonzero(np.isin(faces, samples).all(axis=1)))
        scopes[index] = (set(body.tolist()), set(regions[surface]), samples)
    return scopes


def _measure_patch(vertices, faces, cad, contact, scope, crossing, affected, inside, policy):
    _, region, samples = scope
    surface = contact["surface"]
    cad_ids = sorted(region)
    normal = cad.normals[cad_ids[0]]
    origin = cad.triangles[cad_ids[0], 0]
    patch = dict(body_part=contact["body_part"], surface=surface, role=contact["role"],
                 max_depth_m=0., area_m2=0., projected_area_m2=0., volume_proxy_m3=0.,
                 intrusions=[], sample_ids=[], signed_distances_m=[], distances_m=[],
                 points_m=[], normals=[], sample_cad_face_ids=[])
    if (np.any(cad.normals[cad_ids] @ normal < 1. - 1e-9)
            or np.max(np.abs((cad.triangles[cad_ids] - origin) @ normal)) > SURFACE_EPS_M):
        return patch, "incompatible_contact_patch"
    if not _connected_to_crossings(affected, {a for a, _ in crossing}, faces):
        return patch, "unwitnessed_containment"

    # Single ownership for clips whose projection lies on an original mesh seam.
    owned_edges = {}
    for face in cad_ids:
        for u, v in zip(cad.faces[face], np.roll(cad.faces[face], -1)):
            owned_edges.setdefault(tuple(sorted((u, v))), face)
    used_faces = {c for _, c in crossing}
    outside = False
    for face in sorted(affected):
        triangle = vertices[faces[face]]
        signed = (triangle - origin) @ normal
        polygon = _negative_polygon(triangle, signed)
        if len(polygon) < 3:
            continue
        area = np.linalg.norm(_area_vectors(polygon), axis=1).sum()
        projected = polygon - ((polygon - origin) @ normal)[:, None] * normal
        low, high = projected.min(axis=0) - SURFACE_EPS_M, projected.max(axis=0) + SURFACE_EPS_M
        candidates = region.intersection(cad.index.intersection(np.r_[low, high]))
        covered = 0.
        for target in sorted(candidates):
            cad_triangle = cad.triangles[target]
            clipped = _footprint(polygon, cad_triangle, normal)
            if len(clipped) < 3:
                continue
            on_other_owner = False
            for u, v in zip(cad.faces[target], np.roll(cad.faces[target], -1)):
                if owned_edges[tuple(sorted((u, v)))] == target:
                    continue
                start, end = cad.vertices[[u, v]]
                axis = np.cross(normal, end - start)
                if np.max(np.abs((clipped - start) @ axis)) <= 1e-11 * np.linalg.norm(axis):
                    on_other_owner = True
                    break
            if on_other_owner:
                continue
            areas = _area_vectors(clipped)
            skin_area = np.linalg.norm(areas, axis=1).sum()
            if skin_area <= 1e-16:
                continue
            projected_areas = np.abs(areas @ normal)
            depths = np.maximum(0., (origin - clipped) @ normal)
            mean_depths = (depths[0] + depths[1:-1] + depths[2:]) / 3.
            if max(depths) <= SURFACE_EPS_M and areas.sum(axis=0) @ normal > 0:
                return patch, "same_facing_surface"
            used_faces.add(target)
            covered += skin_area
            patch["max_depth_m"] = max(patch["max_depth_m"], float(max(depths)))
            patch["area_m2"] += float(skin_area)
            patch["projected_area_m2"] += float(projected_areas.sum())
            patch["volume_proxy_m3"] += float(projected_areas @ mean_depths)
            patch["intrusions"].append(dict(body_face_id=face, cad_face_id=target,
                                            polygon_m=clipped.tolist(), depth_m=depths.tolist()))
        if signed.min() < -SURFACE_EPS_M:
            outside |= not np.isclose(covered, area, rtol=1e-8, atol=1e-14)
    if outside or not patch["intrusions"]:
        return patch, "outside_finite_contact_patch"

    # Check which side is solid on the original closed CAD, even for reversed or nested shells.
    centers = cad.triangles[sorted(used_faces)].mean(axis=1)
    offset = 4 * SURFACE_EPS_M * normal
    outward, inward = np.split(np.abs(igl.winding_number(
        cad.vertices, cad.faces, np.vstack((centers + offset, centers - offset))
    )), 2)
    if not (np.all(outward < .1) and np.all(inward > .9) and np.all(inward < 1.1)):
        return patch, "unknown_contact_solid_side"
    for measured, cap, reason in (
        ("max_depth_m", policy.max_depth_m, "depth_exceeded"),
        ("area_m2", policy.max_area_m2, "area_exceeded"),
        ("volume_proxy_m3", policy.max_volume_m3, "volume_proxy_exceeded"),
    ):
        if patch[measured] > cap and not np.isclose(patch[measured], cap, rtol=1e-12, atol=0.):
            return patch, reason

    points = vertices[samples]
    signed = (points - origin) @ normal
    projected = points - signed[:, None] * normal
    hit = cad.nearest(projected, surface)
    max_gap = float(contact.get("max_gap_m", .010))
    if not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Positive contacts need a finite, positive gap window.")
    known = (signed >= -SURFACE_EPS_M) | np.isin(samples, sorted(inside))
    eligible = ((hit.distance_m <= SURFACE_EPS_M) & known
                & (signed >= -policy.max_depth_m - 1e-12) & (np.abs(signed) <= max_gap))
    patch.update(sample_ids=samples[eligible].tolist(), signed_distances_m=signed[eligible].tolist(),
                 distances_m=np.abs(signed[eligible]).tolist(), points_m=hit.closest_m[eligible].tolist(),
                 normals=hit.normal[eligible].tolist(), sample_cad_face_ids=hit.face_id[eligible].tolist())
    return patch, None


def inspect_declared_overlap(vertices, faces, cad: OriginalMesh, contacts, strict_cad, policy: OverlapPolicy):
    """Inspect the unchanged exact CAD receipt for the supplied original meshes.

    Positive contacts use the usual `body_part`, `surface`, `role`, `samples` and
    optional `max_gap_m` keys. Optional `body_face_ids` are an explicit trusted
    anatomical patch. Without them all three triangle vertices must be samples.
    Only finite, consistently outward planar CAD patches can receive an allowance.
    The area measures skin under the plane, including coplanar overlap. The
    volume proxy integrates penetration depth over the normal projection of that
    skin. A strict receipt with the verifier's certified separated mouth cap is
    sufficient for reverse containment. The receipt must belong to these meshes.

    Each patch carries original face/vertex IDs, clipped polygons and finite
    contact projections. Only a passing result certifies the aggregated IDs or
    authorizes use of those projections. This call evaluates the CAD allowance.
    """
    vertices, faces = _mesh_arrays(vertices, faces)
    contacts = tuple(contacts)
    result = dict(status="fail", reason=None, patches=[], allowed_surface_pairs=[],
                  allowed_inside_body_ids=[], blocking_surface_pairs=[],
                  blocking_inside_body_ids=[], blocking_inside_cad_ids=[])

    def finish(reason, status="fail"):
        result.update(status=status, reason=reason)
        return result

    if not cad.closed or not strict_cad.get("cad_closed"):
        return finish("unknown_cad_solid", "uncertain")
    pairs = {tuple(pair) for pair in strict_cad["surface_pairs"]}
    inside = set(strict_cad["inside_body_ids"])
    result.update(blocking_surface_pairs=[list(pair) for pair in sorted(pairs)],
                  blocking_inside_body_ids=sorted(inside),
                  blocking_inside_cad_ids=sorted(strict_cad["inside_cad_ids"]))
    if strict_cad["inside_cad_vertices"] or strict_cad["inside_cad_ids"]:
        return finish("reverse_containment")
    if strict_cad["status"] == "pass" and not (pairs or inside):
        return finish("strict_cad_pass", "pass")
    if not (strict_cad["body_closed"] or strict_cad["containment_uses_separated_body_cap"]):
        return finish("unknown_containment", "uncertain")
    if (strict_cad["status"] != "fail" or not (pairs or inside)
            or len(pairs) != strict_cad["surface_pair_count"]
            or len(inside) != strict_cad["inside_body_vertices"]):
        return finish("incomplete_exact_receipt", "uncertain")

    scopes = _scope_contacts(contacts, faces, len(vertices), cad)
    assignments = {}
    by_contact = {}
    for face, target in sorted(pairs):
        options = [index for index, (body, region, _) in scopes.items()
                   if face in body and target in region]
        if not options:
            return finish("undeclared_surface_pair")
        if len(options) != 1 or (face in assignments and assignments[face] != options[0]):
            return finish("ambiguous_contact_scope")
        index = assignments[face] = options[0]
        by_contact.setdefault(index, set()).add((face, target))
    if not by_contact:
        return finish("unwitnessed_containment")
    incident = np.flatnonzero(np.isin(faces, sorted(inside)).any(axis=1))
    for face in incident:
        if face in assignments:
            continue
        options = [index for index in by_contact if face in scopes[index][0]]
        if len(options) != 1:
            return finish("undeclared_containment" if not options else "ambiguous_contact_scope")
        assignments[face] = options[0]
    if not inside.issubset(faces[incident].ravel()):
        return finish("undeclared_containment")

    # One intrusive skin region may not enter through one declared surface and
    # leave through another, even when each individual depth is shallow.
    vertex_owners = {}
    for face in incident:
        owner = assignments[face]
        for vertex in inside.intersection(faces[face]):
            if vertex_owners.setdefault(vertex, owner) != owner:
                return finish("overlap_connects_contact_patches")

    for index, crossing in sorted(by_contact.items()):
        affected = [face for face, owner in assignments.items() if owner == index]
        patch_inside = inside.intersection(faces[affected].ravel())
        patch, reason = _measure_patch(vertices, faces, cad, contacts[index], scopes[index],
                                       crossing, affected, patch_inside, policy)
        patch.update(contact_index=index, surface_pairs=[list(pair) for pair in sorted(crossing)],
                     inside_body_ids=sorted(patch_inside))
        result["patches"].append(patch)
        if reason:
            return finish(reason)
    result.update(allowed_surface_pairs=result["blocking_surface_pairs"],
                  allowed_inside_body_ids=sorted(inside), blocking_surface_pairs=[],
                  blocking_inside_body_ids=[])
    return finish("declared_shallow_overlap", "pass")
