"""Exact broad-phase and wrench-margin work reuse for opt-in joint search."""

from functools import lru_cache
from weakref import WeakKeyDictionary

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from .acceptance import FRICTION, contact_measurement, estimated_com
from .geometry import SURFACE_EPS_M, _spatial_index, _triangle_relation
from .p4_nearfield import ChordRig, FaceNeighborhood
from .p4_support import Margin, _directions, contact_hull


class RegionalNeighborhood(FaceNeighborhood):
    """Index swept AABBs only where the unchanged path rule acts on pairs."""

    def __init__(self, faces, labels, scopes, *, excluded=(), rest=None):
        super().__init__(faces, labels, scopes, excluded=excluded, rest=rest)
        self.regions = tuple(self.active[self.labels[self.active] == label] for label in range(len(self.lookup)))
        self.layer = tuple((a, b) for a, b in sorted(scopes)
                           if max(a, b) < len(self.regions) and len(self.regions[a]) and len(self.regions[b]))
        self.triangles = self.faces[self.active]
        self.local = np.empty(len(faces), dtype=np.int64)
        self.local[self.active] = np.arange(len(self.active))

    def path_pairs(self, start, end, error, active_regions):
        # The original end-hit and interval gates ignore all already-active regions.
        layers = [(a, b) for a, b in self.layer if (a, b) not in active_regions]
        if not layers:
            return np.empty((0, 2), dtype=np.int64)
        first, last = start[self.triangles], end[self.triangles]
        radii = np.asarray(error)[self.triangles].max(axis=1)[:, None]
        low = np.minimum(first.min(axis=1), last.min(axis=1))-radii
        high = np.maximum(first.max(axis=1), last.max(axis=1))+radii
        trees, hits = {}, []
        for a, b in layers:
            left_faces, right_faces = self.regions[a], self.regions[b]
            left_ids = self.local[left_faces]
            if b not in trees:
                right_ids = self.local[right_faces]
                trees[b] = _spatial_index(np.c_[low[right_ids], high[right_ids]])
            indices, count = trees[b].intersection_v(low[left_ids], high[left_ids])
            left, right = np.repeat(left_faces, count.astype(np.int64)), right_faces[indices]
            if a == b:
                canonical = left < right
                left, right = left[canonical], right[canonical]
            else:
                left, right = np.minimum(left, right), np.maximum(left, right)
            if len(left):
                keep = ~(self.faces[left, :, None] == self.faces[right, None, :]).any(axis=(1, 2))
                keep &= ~np.isin(left*len(self.faces)+right, self.excluded)
                hits.append(np.c_[left[keep], right[keep]])
        if not hits:
            return np.empty((0, 2), dtype=np.int64)
        pairs = np.concatenate(hits)
        return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]

    def crossings(self, vertices, pairs):
        # Swept pairs usually have many separated endpoint boxes.
        triangles = vertices[self.faces[pairs]]
        lows, highs = triangles.min(axis=2), triangles.max(axis=2)
        overlap = np.all(np.maximum(lows[:, 0], lows[:, 1]) <=
                         np.minimum(highs[:, 0], highs[:, 1])+SURFACE_EPS_M, axis=1)
        return super().crossings(vertices, pairs[overlap])


_SHAPES = WeakKeyDictionary()


def face_adjacency(faces):
    incidence = csr_matrix((np.ones(faces.size, dtype=bool),
                            (np.repeat(np.arange(len(faces)), 3), faces.ravel())))
    return incidence@incidence.T


def static_search(body, rest_decode, scopes, excluded, labels):
    if body not in _SHAPES:
        zero = np.zeros((55, 3), np.float32)
        _SHAPES[body] = (rest_decode(body, zero, np.zeros(3, np.float32))[0], ChordRig(body),
                         face_adjacency(body.faces))
    rest, rig, _ = _SHAPES[body]
    return RegionalNeighborhood(body.faces, labels, scopes, excluded=excluded, rest=rest), rig


def raw_pairs(vertices, faces, adjacency=None):
    """Conservative bucketed center queries followed by the original exact test."""
    triangles = np.asarray(vertices, dtype=float)[faces]
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    centers = (low+high)*.5
    half = ((high-low)*.5).max(axis=1)
    levels = np.floor(np.log2(np.maximum(half, 1.e-12))).astype(int)
    groups = [np.flatnonzero(levels == level) for level in np.unique(levels)]
    trees = [cKDTree(centers[ids]) for ids in groups]
    if adjacency is None:
        adjacency = face_adjacency(faces)
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normal_size = np.linalg.norm(normals, axis=1)
    result = set()
    for i, a in enumerate(groups):
        for j in range(i, len(groups)):
            b = groups[j]
            hits = trees[j].query_ball_point(centers[a], half[a]+half[b].max()+1.e-12,
                                            p=np.inf, return_sorted=False)
            n = np.fromiter((len(row) for row in hits), dtype=np.int64, count=len(a))
            if not n.sum():
                continue
            u, v = np.repeat(a, n), b[np.concatenate(hits).astype(np.int64)]
            if i == j:
                direction = u < v
                u, v = u[direction], v[direction]
            if not len(u):
                continue
            keep = (np.all(np.maximum(low[u], low[v]) <= np.minimum(high[u], high[v]), axis=1)
                    & ~np.asarray(adjacency[u, v]).reshape(-1))
            u, v = u[keep], v[keep]
            if not len(u):
                continue
            # A strict separation by either triangle's plane cannot be an
            # original hit. Keep all near-plane and degenerate cases for igl.
            separated = np.zeros(len(u), dtype=bool)
            for source, target in ((u, v), (v, u)):
                signed = np.einsum('nvi,ni->nv', triangles[source]-triangles[target, :1], normals[target])
                tolerance = normal_size[target]*1.e-10 + 1.e-16
                separated |= ((signed.min(axis=1) > tolerance) | (signed.max(axis=1) < -tolerance))
            for left, right in zip(u[~separated], v[~separated], strict=True):
                x, y = sorted((int(left), int(right)))
                if _triangle_relation(triangles[x], triangles[y])[0]:
                    result.add((x, y))
    return result


def trial_self_pairs(verifier, vertices, q, t, contacts):
    """Equivalent trial-only classification; the independent verifier is unchanged."""
    body = verifier.body
    original = raw_pairs(vertices, body.faces, _SHAPES[body][2])
    pending = original-verifier.baseline_pairs-verifier.intrinsic_patch_pairs
    labels, components = verifier.face_labels, verifier.face_components
    eyes = verifier.eyeball_interfaces
    pairs = sorted((a, b) for a, b in pending if (
        tuple(sorted((labels[a], labels[b]))), tuple(sorted((components[a], components[b])))) not in eyes)
    if verifier.fold_classifier is not None:
        pairs = verifier.fold_classifier.classify(vertices, pairs, exhaustive=False)['blocking_pairs']
    if verifier.toe_classifier is not None:
        pairs = verifier.toe_classifier.classify(vertices, q, t, pairs)['blocking_pairs']
    if verifier.thigh_atlas is not None:
        thighs = [verifier.thigh_atlas.measure_contact(vertices, edge) for edge in contacts
                  if edge['surface'] in ('left_thigh', 'right_thigh')]
        if thighs:
            pairs = verifier.thigh_atlas.classify(vertices, pairs, thighs)['blocking_pairs']
    return dict(new_pairs=pairs, new_label_pairs=[tuple(sorted((labels[a], labels[b]))) for a, b in pairs])


_GRAVITY = np.array([0., 0., 1., 0., 0., 0.])
_GRID = .256 / 4096
_MARGIN_FACTOR = np.cos(np.pi/8)*1000


@lru_cache(maxsize=64)
def _loads(groups):
    names = list(dict.fromkeys(groups))
    rows = np.asarray([np.asarray(groups) == name for name in names], dtype=float)
    return -np.repeat(rows, 4, axis=1), np.full(len(names), -.01)


def wrench_margin(points, normals, groups, center):
    """Recover the old 12-bisection result from certified adjacent grid points.

    With total force fixed, the torque change per unit horizontal COM shift
    is constant. Maximizing shift along each original ray is a linear program.
    Its prediction only proposes a bracket. The original force constraints
    confirm the quantized feasible side and the immediately following side.
    """
    points, normals = np.asarray(points, float), np.asarray(normals, float)
    com = np.asarray(center, float)
    if not len(points):
        return Margin(False, None)
    if np.all(normals == [0., 0., 1.]) and np.all(points[:, 2] == points[0, 2]):
        # Coplanar upward rays with zero net horizontal force cannot support
        # a COM outside this envelope. Leave a tolerance guard for HiGHS.
        if np.any(com[:2] < points[:, :2].min(axis=0)-1.e-4) or np.any(
                com[:2] > points[:, :2].max(axis=0)+1.e-4):
            return Margin(False, None)
    axes = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    tangent = np.cross(axes, normals)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    other = np.cross(normals, tangent)
    dirs = np.stack((tangent, -tangent, other, -other), axis=1)
    forces = normals[:, None]+FRICTION*dirs
    group_matrix, group_limits = _loads(tuple(groups))
    objective = np.ones(4*len(points))

    def wrench(c):
        torque = np.cross((points-c)[:, None], forces)
        return np.c_[forces.reshape(-1, 3), torque.reshape(-1, 3)].T

    def feasible(c):
        return linprog(objective, A_eq=wrench(c), b_eq=_GRAVITY, A_ub=group_matrix,
                       b_ub=group_limits, bounds=(0, None), method='highs').success

    if not feasible(com):
        return Margin(False, None)

    matrix = wrench(com)
    ub = np.c_[group_matrix, np.zeros(len(group_limits))]
    radii = []
    for direction in _directions:
        column = np.r_[np.zeros(3), np.cross(-direction, _GRAVITY[:3])]
        fit = linprog(np.r_[np.zeros_like(objective), -1.], A_eq=np.c_[matrix, column],
                      b_eq=_GRAVITY, A_ub=ub, b_ub=group_limits, bounds=(0, None), method='highs')
        if not fit.success:
            break
        radii.append(float(fit.x[-1]))
    # A missing (infeasible or unbounded) prediction falls back to old bisection.
    if len(radii) == len(_directions):
        index = int(np.clip(np.floor(min(radii)/_GRID), 0, 4095))
        lower = index*_GRID
        if (index == 0 or all(feasible(com+lower*d) for d in _directions)) and (
                index == 4095 or not all(feasible(com+(index+1)*_GRID*d) for d in _directions)):
            return Margin(True, lower*_MARGIN_FACTOR)
    low, high = 0., .256
    for _ in range(12):
        mid = (low+high)/2
        if all(feasible(com+mid*d) for d in _directions):
            low = mid
        else:
            high = mid
    return Margin(True, low*_MARGIN_FACTOR)


def measure_fast(vertices, joints, cad, contacts):
    rows = [contact_measurement(vertices, cad, edge) for edge in contacts if edge['role'] == 'support']
    if not rows or any(row['status'] != 'pass' for row in rows):
        return Margin(False, None)
    points, normals, groups = [], [], []
    for i, row in enumerate(rows):
        p, n = np.asarray(row['points_m']), np.asarray(row['normals'])
        keep = contact_hull(p, n)
        points.extend(p[keep])
        normals.extend(n[keep])
        groups.extend([f"{i}:{row['body_part']}"]*len(keep))
    return wrench_margin(points, normals, groups, estimated_com(joints))
