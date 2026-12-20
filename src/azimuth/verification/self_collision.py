"""Independent Placement SAT compatibility and original-face self-intersection ledger."""
from hashlib import sha256

import numpy as np

from .cad import _mesh_arrays, _spatial_index, _triangle_bounds, triangle_evidence
from .policies import SURFACE_EPS_M


# Placement R1-B collision.py, 68b8ef7. Keep its coarse region filter before SAT.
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


def placement_counts(vertices, faces, groups):
    vertices, faces = _mesh_arrays(vertices, faces)
    pairs = sorted(checked_region_pairs())
    ids = {name: faces[group] for name, group in groups.items()}
    if any(not len(ids[name]) for pair in pairs for name in pair):
        raise ValueError("Empty registered region")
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


def crossings(vertices, faces):
    """Closed AABB overlap, unique face ids, no shared vertex. Keep non-strict hits."""
    v, f = _mesh_arrays(vertices, faces)
    triangles = v[f]
    bounds = _triangle_bounds(triangles)
    index = _spatial_index(bounds)
    pairs, strict, coplanar = set(), set(), set()
    excluded = tested = 0
    for start in range(0, len(f), 512):
        block = bounds[start:start+512]
        right, lengths = index.intersection_v(block[:, :3], block[:, 3:])
        left = np.repeat(np.arange(start, start+len(block)), lengths.astype(np.int64))
        distinct = left < right
        left, right = left[distinct], right[distinct]
        shared = (f[left, :, None] == f[right, None, :]).any(axis=(1, 2))
        excluded += int(shared.sum())
        tested += int((~shared).sum())
        for a, b in zip(left[~shared], right[~shared], strict=True):
            hit, cross, plane = triangle_evidence(triangles[a], triangles[b])
            if hit:
                key = int(a), int(b)
                pairs.add(key)
                if cross:
                    strict.add(key)
                if plane:
                    coplanar.add(key)
    return dict(pairs=sorted(pairs), strict=sorted(strict), coplanar=sorted(coplanar),
                non_strict=sorted(pairs-strict), adjacent_excluded=excluded, tested=tested,
                faces=len(f), pair_sha256=sha256(np.asarray(sorted(pairs), dtype="<i8").tobytes()).hexdigest())


def distant(a, b):
    """Only definite, separated regions. An intended palm/thigh interface needs more evidence."""
    if "head" in (a, b):
        return any(k.endswith(("_hand", "_forearm", "_thigh", "_calf", "_foot")) for k in (a, b))
    if (a.endswith("_hand") and b.endswith("_thigh")) or (b.endswith("_hand") and a.endswith("_thigh")):
        return False
    return tuple(sorted((a, b))) in checked_region_pairs()


def _patches(rest, faces, labels, components):
    # StaticVerifier one-ring migration and disconnected eyeball signatures.
    incident = {}
    for i, face in enumerate(faces):
        for vertex in face:
            incident.setdefault(vertex, []).append(i)

    def ring(i):
        return {j for v in faces[i] for j in incident[v] if labels[i] == labels[j]}

    patches, eyes = set(), set()
    for a, b in rest:
        skin = tuple(sorted((int(labels[a]), int(labels[b]))))
        if skin not in {(10, 10), (11, 11), (15, 22), (15, 23), (15, 24)}:
            continue
        if skin in {(15, 23), (15, 24)} and components[a] != components[b]:
            eyes.add((skin, tuple(sorted((components[a], components[b])))))
        patches.update((min(i, j), max(i, j)) for i in ring(a) for j in ring(b) if i != j)
    return patches, eyes


def analyze(vertices, reference, faces, weights, regions, q):
    import igl
    from scipy.spatial.distance import pdist

    current = crossings(vertices, faces)
    rest = crossings(reference, faces)
    seen, base = set(current["pairs"]), set(rest["pairs"])
    changed_class = set(current["strict"]) ^ set(rest["strict"])
    skin = weights[faces].sum(axis=1).argmax(axis=1)
    _, components = igl.facet_components(faces)
    patches, eyes = _patches(base, faces, skin, components)
    known = base & patches
    eye, preserved = set(), set()
    for a, b in seen:
        labels = tuple(sorted((int(skin[a]), int(skin[b]))))
        if ((labels, tuple(sorted((components[a], components[b])))) in eyes
                and not np.any(q[labels[1]])):
            eye.add((a, b))
        elif (a, b) in known and (a, b) not in changed_class:
            ids = faces[[a, b]].ravel()
            if np.max(np.abs(pdist(vertices[ids]) - pdist(reference[ids]))) <= SURFACE_EPS_M:
                preserved.add((a, b))
    explained = eye | preserved
    blocking = {(a, b) for a, b in current["strict"] if distant(regions[a], regions[b])}
    if explained & blocking:
        raise RuntimeError("Contradictory self-intersection classifications")
    unknown = seen - explained - blocking
    return dict(current=current, rest=rest, retained=sorted(seen & base), new=sorted(seen-base),
                disappeared=len(base-seen), migrated_reference=sorted((seen-base) & patches),
                eye_interface=sorted(eye), invariant_reference=sorted(preserved),
                explained=sorted(explained), unexplained=sorted(unknown), blocking=sorted(blocking),
                reason="strict_distant_crossing" if blocking else "unresolved_interface" if unknown else None,
                status="FAIL" if blocking else "UNCERTAIN" if unknown else "PASS")
