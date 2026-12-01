"""Deduplicate static interactions by mapped contact and whole-body directions."""

from dataclasses import dataclass

import numpy as np


# Torso and two directions per arm/leg. Wrist roll, jaw and head are immaterial.
LINKS = ((0, 12), (16, 18), (18, 20), (17, 19), (19, 21),
         (1, 4), (4, 7), (2, 5), (5, 8))
SWAP = (0, 3, 4, 1, 2, 7, 8, 5, 6)


@dataclass(frozen=True)
class PoseEntry:
    id: str
    joints: np.ndarray
    contacts: tuple[tuple[str, str, str], ...]
    space: str


def _side_swap(name):
    for left, right in (('left', 'right'), ('right', 'left')):
        if name.startswith(left+'_'):
            return right+name[len(left):]
    return name


def _features(entry):
    j = np.asarray(entry.joints, dtype=float)
    if j.ndim != 2 or j.shape[0] < 22 or j.shape[1] != 3 or not np.isfinite(j).all():
        raise ValueError('Expected finite furniture-frame SMPL-X joints.')
    side = np.r_[j[2, :2]-j[1, :2], 0.]
    if np.linalg.norm(side) < 1.e-6:
        side = np.r_[j[17, :2]-j[16, :2], 0.]
    if np.linalg.norm(side) < 1.e-6:
        raise ValueError('Hip and shoulder lines cannot define a horizontal heading.')
    side /= np.linalg.norm(side)
    up = np.array([0., 0., 1.])
    frame = np.column_stack((side, np.cross(up, side), up))
    a, b = np.asarray(LINKS).T
    directions = (j[b]-j[a]) @ frame
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 1.e-6):
        raise ValueError('Cannot compare a zero-length macro segment.')
    directions /= lengths[:, None]
    topology = tuple(sorted(set(entry.contacts)))
    mirrored = tuple(sorted((_side_swap(part), _side_swap(region), role) for part, region, role in topology))
    reflected = directions[list(SWAP)]*[-1., 1., 1.]
    return topology, mirrored, directions, reflected


def deduplicate(entries, *, max_segment_deg=15., rms_deg=9.):
    """Keep the first representative and require compatibility with every cluster member."""
    if not (0 < rms_deg <= max_segment_deg < 90):
        raise ValueError('Expected positive macro pose thresholds below 90 degrees.')
    clusters, mapping, decisions = [], {}, []

    def close(curr, earlier):
        at, mt, d, reflected = curr
        bt, _, expected, _ = earlier
        for key, directions in ((at, d), (mt, reflected)):
            if key == bt:
                angles = np.rad2deg(np.arccos(np.clip(np.sum(directions*expected, axis=1), -1., 1.)))
                if max(angles) <= max_segment_deg and np.sqrt(np.mean(angles**2)) <= rms_deg:
                    return dict(mirrored=directions is reflected, max_segment_deg=float(max(angles)),
                                rms_deg=float(np.sqrt(np.mean(angles**2))))
        return None

    for entry in entries:
        if entry.id in mapping:
            raise ValueError(f'Duplicate pose identifier {entry.id!r}')
        features = _features(entry)
        for group in clusters:
            if group[0][0].space != entry.space:
                continue
            comparisons = [close(features, prior) for _, prior in group]
            if all(result is not None for result in comparisons):
                representative = group[0][0].id
                mapping[entry.id] = representative
                decisions.append(dict(id=entry.id, kept=representative, **comparisons[0]))
                group.append((entry, features))
                break
        else:
            clusters.append([(entry, features)])
            mapping[entry.id] = entry.id
    return dict(kept=[group[0][0].id for group in clusters], representative=mapping, merges=decisions)
