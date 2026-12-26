"""Runtime mesh predicates, adapted from Azimuth 91400d4.

Placement skin ownership, separated region test and neutral one-ring/eye
explanations from human/ownership and verification/self_collision.
No scoring imports. The neutral template is the active model, not a target.
"""
from functools import lru_cache
import numpy as np
from .selection import REGIONS as COLUMNS
from .checks import crossings
from .fitting import predict

JOINT_COUNT = 55
SURFACE_EPS_M = 1e-7
REGIONS = {
    "torso": [0, 3, 6, 9, 12, 13, 14],
    "left_upper_arm": [16], "left_forearm": [18], "left_hand": [20, *range(25, 40)],
    "right_upper_arm": [17], "right_forearm": [19], "right_hand": [21, *range(40, 55)],
    "left_thigh": [1], "left_calf": [4], "left_foot": [7, 10],
    "right_thigh": [2], "right_calf": [5], "right_foot": [8, 11],
    "head": [15, 22, 23, 24],
}


def ownership(weights, faces):
    """Return vertex and original-face labels without repairing gaps in ownership."""
    w, f = np.asarray(weights), np.asarray(faces)
    if (w.ndim != 2 or w.shape[1] != JOINT_COUNT or not np.isfinite(w).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f) or not np.issubdtype(f.dtype, np.integer)
            or f.min() < 0 or f.max() >= len(w)):
        raise ValueError("Invalid skin weights or topology")
    scores = np.stack([w[:, ids].sum(axis=1) for ids in REGIONS.values()], axis=1)
    owners = np.where(scores.max(axis=1) >= .5, scores.argmax(axis=1), -1)
    ids = owners[f]
    names = np.array([*REGIONS, "boundary", "unassigned"])
    labels = np.where((ids < 0).any(axis=1), -1,
                      np.where((ids == ids[:, :1]).all(axis=1), ids[:, 0], -2))
    return names[owners].tolist(), names[labels].tolist()



assert list(REGIONS.values()) == list(COLUMNS)


@lru_cache(None)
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


def _straddle_mm(triangles, other):
    """Local transverse span on both sides of the opposing face, not SDF depth."""
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    z = np.einsum('nij,nj->ni', other-triangles[:, :1], normals)
    return np.maximum(0, np.minimum(z.max(1), -z.min(1))) * 1000


class Interfaces:
    def __init__(self, body):
        import igl
        self.faces = body.faces
        weights = body.weights.numpy()
        self.labels = ownership(weights, self.faces)[1]
        self.skin = weights[self.faces].sum(1).argmax(1)
        self.components = igl.facet_components(self.faces)[1]
        self.rest = predict(body, np.zeros((55, 3), np.float32), np.zeros(3, np.float32))['vertices']
        neutral = crossings(self.rest, self.faces)
        self.base = set(neutral['pairs'])
        self.strict = set(neutral['strict'])
        patches, self.eyes = _patches(self.base, self.faces, self.skin, self.components)
        self.known = patches & self.base

    def inspect(self, ledger, q):
        from scipy.spatial.distance import pdist
        v, hit = ledger['local'], ledger['hit']
        seen = set(hit['pairs'])
        strict = set(hit['strict'])
        explained, blocking = set(), set()
        by_pair, severity = {}, {}
        for a, b in seen:
            labels = tuple(sorted((int(self.skin[a]), int(self.skin[b]))))
            signature = (labels, tuple(sorted((self.components[a], self.components[b]))))
            if signature in self.eyes and not np.any(q[labels[1]]):
                explained.add((a, b))
            elif (a, b) in self.known and (((a, b) in strict) == ((a, b) in self.strict)):
                ids = self.faces[[a, b]].ravel()
                if np.max(abs(pdist(v[ids])-pdist(self.rest[ids]))) <= SURFACE_EPS_M:
                    explained.add((a, b))
        if strict:
            ij = np.array(sorted(strict))
            x, y = v[self.faces[ij]].astype(float).transpose(1, 0, 2, 3)
            spans = np.minimum(_straddle_mm(x, y), _straddle_mm(y, x))
            for (a, b), span in zip(sorted(strict), spans):
                i, j = sorted((self.labels[a], self.labels[b]))
                if distant(i, j):
                    group = 'blocking'
                    blocking.add((a, b))
                elif (a, b) in explained:
                    continue
                elif i in ('unassigned', 'boundary') or j in ('unassigned', 'boundary'):
                    group = 'boundary'
                elif i.endswith('_hand') and j.endswith('_thigh') or j.endswith('_hand') and i.endswith('_thigh'):
                    group = 'hand_thigh'
                elif i == j:
                    group = 'same'
                else:
                    group = 'interface'
                key = '|'.join((group, i, j))
                by_pair[key] = by_pair.get(key, 0) + 1
                severity[key] = max(severity.get(key, 0.), float(span))
        if explained & blocking:
            raise ValueError('contradictory mesh evidence')
        unknown = seen - explained - blocking
        return dict(status='FAIL' if blocking else 'UNCERTAIN' if unknown else 'PASS',
                    explained=len(explained), unresolved=len(unknown), blocking=len(blocking),
                    retained_rest=len(seen & self.base), new_vs_rest=len(seen-self.base),
                    groups=by_pair, span_mm=severity, strict_ids=sorted(strict),
                    blocking_ids=sorted(blocking))


def compare(a, b):
    """No new distant pair class, worsening blocking group or severe interface."""
    reasons = []
    if a['status'] == 'PASS' and b['status'] == 'UNCERTAIN':
        reasons.append('lost_self_clearance')
    for key, number in sorted(b['groups'].items()):
        kind = key.split('|')[0]
        delta = number - a['groups'].get(key, 0)
        growth = b['span_mm'][key] - a['span_mm'].get(key, 0.)
        if kind == 'blocking':
            if delta > 0 or growth > 2:
                reasons.append('blocking:' + key)
        elif kind == 'hand_thigh':
            if delta > 0 or growth > 1:
                reasons.append('hand_thigh:' + key)
        elif growth > 2 or (delta >= 32 and growth > 1):
            reasons.append('local_span:' + key)
    return reasons
