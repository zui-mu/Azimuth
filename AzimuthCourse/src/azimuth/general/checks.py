# Azimuth verification subset 9bda945. Report strict triangle pairs, not certification.
import numpy as np
from hashlib import sha256
from .cad_exact import _mesh_arrays,_spatial_index,_triangle_bounds,_triangle_relation

def _pose(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (55, 3) or not np.isfinite(q).all():
        raise ValueError("Expected finite native axis-angle radians")
    return q

def prior(q):
    """StaticVerifier.joint_prior, efec0aeb. No global orientation veto."""
    from scipy.spatial.transform import Rotation

    q = _pose(q)
    lower = Rotation.from_rotvec(q[[4, 5, 12, 15]]).as_matrix()
    knees = np.rad2deg(np.arctan2(lower[:2, 2, 1], lower[:2, 1, 1]))
    head = lower[2] @ lower[3]
    yaw = np.rad2deg(np.arctan2(head[0, 2], head[2, 2]))
    wrists = Rotation.from_rotvec(q[[20, 21]]).as_quat()
    twist = np.rad2deg(2 * np.arctan2(np.abs(wrists[:, 0]), np.abs(wrists[:, 3])))
    names = ("left_knee_bend", "right_knee_bend", "head_axial_rotation",
             "left_wrist_axial_rotation", "right_wrist_axial_rotation")
    raw = dict(zip(names, map(float, [*knees, yaw, *twist]), strict=True))
    limits = dict(zip(names, [[-8, 155]]*2 + [[-85, 85]] + [[0, 90]]*2, strict=True))
    bad = [k for k, x in raw.items() if not limits[k][0] <= x <= limits[k][1]]
    return dict(status="FAIL" if bad else "PASS", raw_deg=raw, bounds_deg=limits,
                display_deg={k: round(x, 3) for k, x in raw.items()}, violations=bad,
                decision="closed bounds on unrounded degrees")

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
            hit, cross = _triangle_relation(triangles[a], triangles[b])
            if hit:
                key = int(a), int(b)
                pairs.add(key)
                if cross:
                    strict.add(key)

    return dict(pairs=sorted(pairs), strict=sorted(strict), coplanar=None,
                non_strict=sorted(pairs-strict), adjacent_excluded=excluded, tested=tested,
                faces=len(f), pair_sha256=sha256(np.asarray(sorted(pairs), dtype="<i8").tobytes()).hexdigest())
