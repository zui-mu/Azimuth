"""Original-face witnesses and a conservative guard for articulated trial paths."""

from dataclasses import dataclass

import numpy as np

from .geometry import SURFACE_EPS_M, _spatial_index, _triangle_relation


NEIGHBOR_RADIUS_M = .008
REPULSION_BAND_M = .0025
# SMPL-X dominant skin labels, symmetric pairs. Active exact diagnostics can add scopes.
SCOPES = {(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (4, 7), (5, 8), (10, 10), (11, 11)}
SCOPES |= {tuple(sorted((a, b))) for a in (6, 9, 12, 13, 14) for b in (16, 17, 18, 19)}
SCOPES |= {(16, 18), (17, 19), (18, 20), (19, 21), (0, 20), (0, 21), (1, 20), (2, 21)}


def fixed_decrease(current, trial, epsilon=1.e-9):
    return bool(np.isfinite(trial).all() and (current @ current) - (trial @ trial) > epsilon)


def _axes(triangles):
    a, b = triangles[:, 0], triangles[:, 1]
    ea, eb = np.roll(a, -1, axis=1)-a, np.roll(b, -1, axis=1)-b
    na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
    def normalize(v):
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.divide(v, norm, out=np.zeros_like(v), where=norm > 1e-14)

    return normalize(np.concatenate((na[:, None], nb[:, None],
        np.cross(ea[:, :, None], eb[:, None, :]).reshape(-1, 9, 3),
        np.cross(normalize(na)[:, None], ea), np.cross(normalize(nb)[:, None], eb)), axis=1))


def _gaps(triangles, axes):
    a, b = (np.einsum("nvi,nki->nvk", corners, axes) for corners in triangles.transpose(1, 0, 2, 3))
    return b.min(axis=1)-a.max(axis=1), a.min(axis=1)-b.max(axis=1)


def _separation(triangles):
    axes = _axes(triangles)
    fwd, back = _gaps(triangles, axes)
    gaps = np.maximum(fwd, back)
    gaps[np.linalg.norm(axes, axis=-1) < .5] = -np.inf
    i = np.arange(len(axes))
    j = np.argmax(gaps, axis=1)
    direction = axes[i, j] * np.where(fwd[i, j] >= back[i, j], 1., -1.)[:, None]
    return gaps[i, j], direction


@dataclass(frozen=True)
class NearWitnesses:
    pairs: np.ndarray
    support: np.ndarray
    axes: np.ndarray

    def residual(self, mesh):
        patch = np.einsum("bnfvi,ni->bnfv", mesh[:, self.support], self.axes)
        gap = patch[:, :, 1].min(axis=-1)-patch[:, :, 0].max(axis=-1)
        # C1 quadratic onset with constant slope inside the core and in penetration.
        d = np.maximum(REPULSION_BAND_M-gap, 0.)
        knee = REPULSION_BAND_M/2
        return 12.*np.where(d < knee, d*d/(2*knee), d-knee/2)


class FaceNeighborhood:
    def __init__(self, faces, labels, scopes=SCOPES, *, excluded=(), rest=None):
        self.faces = np.asarray(faces, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.lookup = np.zeros((int(self.labels.max())+1,)*2, dtype=bool)
        for a, b in scopes:
            if max(a, b) < len(self.lookup):
                self.lookup[a,b] = self.lookup[b,a] = True
        self.active = np.flatnonzero(self.lookup[self.labels].any(axis=1))
        self.excluded = np.unique([int(a)*len(faces)+int(b) for a,b in excluded]).astype(np.int64)
        self.rest = rest

    def pairs(self, start, end=None, *, error=None, pad=0.):
        f = self.faces[self.active]
        a = start[f]
        lo, hi = a.min(axis=1), a.max(axis=1)
        if end is not None:
            b = end[f]
            lo, hi = np.minimum(lo, b.min(axis=1)), np.maximum(hi, b.max(axis=1))
        error = 0. if error is None else np.asarray(error)[f].max(axis=1)[:, None]
        lo, hi = lo-error, hi+error
        tree = _spatial_index(np.c_[lo,hi])
        right, sizes = tree.intersection_v(lo-pad, hi+pad)
        left = np.repeat(self.active, sizes.astype(np.int64))
        right = self.active[right]
        keep = (left < right) & self.lookup[self.labels[left], self.labels[right]]
        left, right = left[keep], right[keep]
        keep = ~(self.faces[left, :, None] == self.faces[right, None, :]).any(axis=(1,2))
        keep &= ~np.isin(left*len(self.faces)+right, self.excluded)
        pairs = np.c_[left[keep],right[keep]]
        return pairs[np.lexsort((pairs[:,1],pairs[:,0]))]

    def witnesses(self, vertices, *, limit=80):
        pairs = self.pairs(vertices, pad=NEIGHBOR_RADIUS_M)
        batches = []
        for begin in range(0, len(pairs), 1024):
            batch = pairs[begin:begin+1024]
            triangles = vertices[self.faces[batch]]
            gaps, axes = _separation(triangles)
            take = np.isfinite(gaps) & (gaps < REPULSION_BAND_M)
            if self.rest is not None and np.any(take):
                ids = np.flatnonzero(take)
                rest_gap, _ = _separation(self.rest[self.faces[batch[ids]]])
                # Smooth regions close in the unposed skin do not generate soft forces.
                # Exact path checks still consider them.
                take[ids] &= (rest_gap > REPULSION_BAND_M) | (gaps[ids] < -SURFACE_EPS_M)
            if np.any(take):
                batches.append((batch[take], gaps[take], axes[take]))
        if not batches:
            return NearWitnesses(pairs[:0], self.faces[pairs[:0]], np.empty((0,3)))
        pair, gap, axes = map(np.concatenate, zip(*batches, strict=True))
        # Rank deterministically with spatially distinct face pairs.
        order = np.lexsort((pair[:,1],pair[:,0],gap))
        chosen = order[:limit]
        return NearWitnesses(pair[chosen], self.faces[pair[chosen]], axes[chosen])

    def crossings(self, vertices, pairs):
        triangles = vertices[self.faces[pairs]]
        gap, _ = _separation(triangles)
        return {tuple(map(int,pair)):max(0., -float(depth))
                for pair, faces, depth in zip(pairs,triangles,gap,strict=True)
                if depth <= SURFACE_EPS_M and _triangle_relation(*faces)[0]}


def interval_safe(query, frame, error, left, right, pairs, *, depth=5):
    """Prove each pair separated along the path by a fixed axis over every subinterval."""
    if not len(pairs):
        return True
    verts = query.faces[pairs]
    start = frame(left)[verts]
    end = frame(right)[verts]
    padding = np.asarray(error)[verts].max(axis=2).sum(axis=1) * (right-left)**2 + SURFACE_EPS_M
    axes = _axes(start)
    min0, min1 = _gaps(start, axes), _gaps(end, axes)
    forward = np.minimum(min0[0], min1[0]).max(axis=1)
    backward = np.minimum(min0[1], min1[1]).max(axis=1)
    still = pairs[np.maximum(forward, backward) <= padding]
    if not len(still):
        return True
    if depth == 0:
        return False
    mid = (left+right)/2
    if query.crossings(frame(mid), still):
        return False
    return (interval_safe(query, frame, error, left, mid, still, depth=depth-1)
            and interval_safe(query, frame, error, mid, right, still, depth=depth-1))


class ChordRig:
    """Constants for a second-derivative bound of the same SMPL-X skinning."""

    def __init__(self, body):
        self.parents = body.parents
        self.offsets = np.r_[0., np.linalg.norm(body.joint_offsets.numpy(), axis=1)]
        self.weights = body.weights.numpy().astype(float)
        if (self.weights < 0).any():
            raise ValueError("Nonnegative skinning weights are required for the motion bound.")
        self.corrective = np.linalg.norm(body.pose_basis.numpy().reshape(-1,3,54,9),axis=(1,3))
        self.rest_reach = np.max(np.linalg.norm(body.template.numpy()[:,None]-body.rest_joints.numpy()[None],axis=-1)
                                 * (self.weights > 0), axis=1)


def skin_chord_error(rig, dq, correction_offset=0.):
    """Bound vertex deviation from its endpoint chord over a unit parameter step.

    A local exponential has rotation derivative norms bounded by |dq| and |dq|².
    Product derivatives sum rates along each ancestor chain. The interpolation
    remainder of a twice differentiable vector is at most max |v''| / 8.
    """
    local = np.linalg.norm(dq, axis=1)
    rates, offsets = local.copy(), np.zeros(len(local))
    for i, p in enumerate(rig.parents, 1):
        rates[i] += rates[p]
        offsets[i] = offsets[p]+rig.offsets[i]*rates[p]**2
    speed = rig.corrective @ (np.sqrt(3.)*local[1:])
    accel = rig.corrective @ (np.sqrt(3.)*local[1:]**2)
    reach = rig.rest_reach+correction_offset+speed
    blend = rig.weights
    return (reach*(blend @ rates**2)+2*speed*(blend @ rates)
            + accel*blend.sum(axis=1)+blend @ offsets)/8
