"""NumPy evidence for fixed original-face blockers. No collision exemptions."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

import numpy as np


CACHE_VERSION = 'p7b-1'
_EPS = 1.e-10
_CACHE = OrderedDict()


def _frozen(array):
    data = np.asarray(array, dtype='<i8', order='C')
    return np.frombuffer(data.tobytes(), dtype='<i8').reshape(data.shape)


@dataclass(frozen=True)
class TopologyIndex:
    key: tuple
    faces: np.ndarray
    neighbors: tuple
    segments: MappingProxyType
    shells: MappingProxyType


def _mesh_edges(faces):
    incidence = defaultdict(list)
    for i, (a, b, c) in enumerate(faces):
        for x, y in ((a, b), (b, c), (c, a)):
            incidence[min(x, y), max(x, y)].append((i, x < y))
    return incidence


def _closed_shells(faces):
    """Return original face components or a reason that local winding is undefined."""
    edges = _mesh_edges(faces)
    if any(len(rows) != 2 for rows in edges.values()):
        return None, 'open_or_nonmanifold_segment'
    if any(rows[0][1] == rows[1][1] for rows in edges.values()):
        return None, 'inconsistent_face_orientation'
    adjacent = defaultdict(list)
    for ((a, _), (b, _)) in edges.values():
        adjacent[a].append(b)
        adjacent[b].append(a)
    visited = set()
    shells = []
    for i in range(len(faces)):
        if i in visited:
            continue
        component = [i]
        visited.add(i)
        for face in component:
            for neighbor in adjacent[face]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    component.append(neighbor)
        shells.append(_frozen(component))
    return tuple(shells), None


def topology_index(faces, vertex_labels):
    faces, labels = np.asarray(faces), np.asarray(vertex_labels)
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or labels.ndim != 1
            or faces.dtype.kind not in 'iu' or labels.dtype.kind not in 'iu'
            or faces.min() < 0 or faces.max() >= len(labels) or labels.min() < 0):
        raise ValueError('Expected original triangle indices and one nonnegative label per vertex.')
    key = (sha256(faces.astype('<i8').tobytes()).hexdigest(),
           sha256(labels.astype('<i8').tobytes()).hexdigest(), CACHE_VERSION)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    faces = _frozen(faces)
    neighbors = [set() for _ in faces]
    for rows in _mesh_edges(faces).values():
        ids = {i for i, _ in rows}
        for i in ids:
            neighbors[i].update(ids-{i})
    parts = labels[faces]
    segments, shells = {}, {}
    for label in map(int, np.unique(labels)):
        ids = _frozen(np.flatnonzero((parts == label).all(axis=1)))
        if len(ids):
            segments[label] = ids
            shells[label] = _closed_shells(faces[ids])
    index = TopologyIndex(key, faces, tuple(tuple(sorted(n)) for n in neighbors),
                          MappingProxyType(segments), MappingProxyType(shells))
    _CACHE[key] = index
    if len(_CACHE) > 8:
        _CACHE.popitem(last=False)
    return index


def _near_hops(index, a, b, limit=4):
    seen, front = {a}, {a}
    for depth in range(1, limit+1):
        front = {j for i in front for j in index.neighbors[i]}-seen
        if b in front:
            return depth
        seen.update(front)
    return None


def _unit_normal(triangle):
    n = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
    length = np.linalg.norm(n)
    return n/length if length > 1.e-15 else None


def _prism(source, target, normal):
    """Clip the source in the finite normal prism of the receiving triangle."""
    polygon = np.asarray(source, dtype=float)
    for a, b in zip(target, np.roll(target, -1, axis=0), strict=True):
        dist = (polygon-a) @ np.cross(normal, b-a)
        points = []
        for i, distance in enumerate(dist):
            prior = dist[i-1]
            if (prior >= 0.) != (distance >= 0.):
                points.append(polygon[i-1]+prior/(prior-distance)*(polygon[i]-polygon[i-1]))
            if distance >= 0.:
                points.append(polygon[i])
        if not points:
            return np.empty((0, 3))
        polygon = np.asarray(points)
    return polygon


def _area(polygon, normal):
    if len(polygon) < 3:
        return 0.
    local = polygon-polygon[0]
    return abs(float(np.cross(local, np.roll(local,-1,axis=0)).sum(axis=0) @ normal))/2.


def _direction(source, target, normal):
    polygon = _prism(source, target, normal)
    if not len(polygon):
        return dict(max_depth_mm=0., signed_range_mm=None, projected_area_mm2=0.)
    distances = (polygon-target[0]) @ normal
    return dict(max_depth_mm=max(0., -float(distances.min())*1000.),
                signed_range_mm=[float(distances.min()*1000.), float(distances.max()*1000.)],
                projected_area_mm2=_area(polygon, normal)*1.e6)


def _plane_section(triangle, distance):
    distance = np.where(abs(distance) <= _EPS, 0., distance)
    points = [p for p, d in zip(triangle, distance, strict=True) if d == 0.]
    for i, di in enumerate(distance):
        dj = distance[i-1]
        if di*dj < 0.:
            points.append(triangle[i-1]+dj/(dj-di)*(triangle[i]-triangle[i-1]))
    return np.asarray(points)


def pair_geometry(first, second):
    """Original-triangle intersection and both finite normal-prism depths."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    a, b = _unit_normal(first), _unit_normal(second)
    res = dict(intersection='disjoint', intersection_length_mm=0., intersection_area_mm2=0.,
               intersection_points_m=[], max_local_depth_mm=None)
    if a is None or b is None:
        return dict(res, intersection='degenerate_unknown')
    d1, d2 = (first-second[0]) @ b, (second-first[0]) @ a
    cross = np.cross(a, b)
    sine = np.linalg.norm(cross)
    if sine <= 1.e-10:
        if np.max(abs(d1)) <= _EPS:
            overlap = _prism(first, second, b)
            if len(overlap):
                area = _area(overlap, b)
                length = np.linalg.norm(overlap[:, None]-overlap[None, :], axis=2).max()
                res.update(intersection='coplanar_area' if area > 1.e-16 else
                           'segment' if length > _EPS else 'point',
                           intersection_length_mm=float(length*1000.) if area <= 1.e-16 else 0.,
                           intersection_area_mm2=area*1.e6, intersection_points_m=overlap.tolist())
    else:
        u, v = _plane_section(first, d1), _plane_section(second, d2)
        if len(u) and len(v):
            direction = cross/sine
            s, t = (u-u[0]) @ direction, (v-u[0]) @ direction
            lo, hi = max(s.min(), t.min()), min(s.max(), t.max())
            if hi >= lo-_EPS:
                overlap = np.maximum(hi-lo, 0.)
                points = [u[0]+lo*direction, u[0]+max(hi,lo)*direction]
                res.update(intersection='segment' if overlap > _EPS else 'point',
                           intersection_length_mm=float(overlap*1000.), intersection_points_m=np.asarray(points).tolist())
    x, y = _direction(first, second, b), _direction(second, first, a)
    maximum = max(x['max_depth_mm'], y['max_depth_mm'])
    res.update(first_into_second=x, second_into_first=y,
               max_local_depth_mm=None if res['intersection']=='disjoint' else
               0. if res['intersection']=='coplanar_area' else maximum)
    return res


def winding_number(points, triangles):
    """Sum oriented solid angles divided by 4π at points off the surface."""
    triangles = np.asarray(triangles, dtype=float)
    winding = []
    for point in points:
        a, b, c = np.moveaxis(triangles-point, 1, 0)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        det = np.einsum('ij,ij->i', a, np.cross(b, c))
        den = la*lb*lc + np.sum(a*b, axis=1)*lc + np.sum(b*c, axis=1)*la + np.sum(c*a, axis=1)*lb
        winding.append(float(np.arctan2(det, den).sum()/(2.*np.pi)))
    return np.asarray(winding)


def _boundary(point, triangles):
    ab, ac = triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
    normal = np.cross(ab, ac)
    length = np.linalg.norm(normal, axis=1)
    delta = point-triangles[:, 0]
    plane = abs(np.sum(delta*normal,axis=1)) <= _EPS*length
    if not plane.any():
        return False
    sub, n = triangles[plane], normal[plane]
    inward = np.cross(n[:, None], np.roll(sub, -1, axis=1)-sub)
    return bool(np.any((np.sum((point-sub)*inward,axis=-1) >= -_EPS*np.linalg.norm(inward,axis=2)).all(axis=1)))


def _segment(vertices, topology, label):
    if label not in topology.segments:
        return None, 'missing_segment'
    shells, reason = topology.shells[label]
    if reason:
        return None, reason
    triangles = vertices[topology.faces[topology.segments[label]]]
    if any(_unit_normal(t) is None for t in triangles):
        return None, 'degenerate_segment_face'
    for ids in shells:
        shell = triangles[ids]
        d = shell-shell[0,0]
        volume = float(np.sum(d[:,0]*np.cross(d[:,1],d[:,2]))/6.)
        if volume <= 1.e-15:
            return None, 'inward_or_zero_volume_segment'
    return triangles, None


def _inside(points, receiver, reason, label):
    if receiver is None:
        return dict(receiver_label=label, status='unknown', reason=reason,
                    states=['unknown']*len(points), winding=[None]*len(points))
    values, states = [], []
    for p in points:
        if _boundary(p, receiver):
            values.append(None)
            states.append('boundary')
        else:
            value = float(winding_number([p], receiver)[0])
            values.append(value)
            states.append('outside' if abs(value) < 1.e-5 else
                          'inside' if value >= 1.-1.e-5 and abs(value-round(value)) < 1.e-5 else 'unknown')
    return dict(receiver_label=label, status='unknown' if 'unknown' in states else 'measured',
                states=states, winding=values)


def audit_pairs(vertices, faces, labels, pairs, label_pairs, *, shape_identity=None, rest_pairs=()):
    """Preserve each frozen pair even if the local evidence is unknown or empty."""
    vertices = np.asarray(vertices,dtype=float)
    if vertices.shape != (len(labels), 3) or not np.isfinite(vertices).all():
        raise ValueError('Expected finite original vertices aligned with labels.')
    index = topology_index(faces, labels)
    rest = {tuple(sorted(pair)) for pair in rest_pairs}
    posed_segments = {}
    result = []
    for (a, b), (la, lb) in zip(pairs, label_pairs, strict=True):
        a,b,la,lb = map(int,(a,b,la,lb))
        first, second = vertices[index.faces[[a,b]]]
        evidence = []
        for sample, label in ((first,lb),(second,la)):
            if la == lb:
                receiver, reason = None, 'same_segment_no_independent_receiver'
            else:
                if label not in posed_segments:
                    posed_segments[label] = _segment(vertices,index,label)
                receiver, reason = posed_segments[label]
            evidence.append(_inside(sample,receiver,reason,label))
        result.append(dict(faces=[a,b], labels=[la,lb], frozen_blocker=True,
                           shared_vertex=bool(np.intersect1d(index.faces[a],index.faces[b]).size),
                           shortest_shared_edge_hops_up_to_4=_near_hops(index,a,b),
                           same_shape_rest_pair=tuple(sorted((a,b))) in rest,
                           geometry=pair_geometry(first,second), inside=evidence,
                           winding_evidence='inner_vertex_observed' if any('inside' in x['states'] for x in evidence)
                           else 'no_inner_vertex_observed'))
    return dict(topology_key=index.key, shape_identity=shape_identity, shape_rest_pair_count=len(rest),
                pairs=result)
