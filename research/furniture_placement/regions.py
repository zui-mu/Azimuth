"""Attribute each body vertex to exactly one anatomical region.

`azimuth.collision.REGIONS` lists SMPL-X *joint* columns, not vertex ids: the
frozen refiner uses it as `weights[:, indices].sum(axis=1)`. Indexing vertices
with those numbers silently samples the wrong part of the body, so this module
owns the joint-to-vertex conversion for the placement line.
"""

import numpy as np

from azimuth.collision import REGIONS

# A vertex must have at least this much skin weight in a region's joints to be
# a candidate, and the winning region must reach this share to be assigned.
MIN_WEIGHT = 0.5


def _scores(weights):
    names = tuple(REGIONS)
    table = np.stack([weights[:, np.asarray(ids, dtype=np.int64)].sum(axis=1)
                      for ids in REGIONS.values()], axis=1)
    return names, table


def body_regions(body):
    """Map region name to vertex ids, each vertex assigned to one region only.

    Ties are broken by the fixed order of REGIONS, so the result is
    deterministic and independent of dict ordering elsewhere.
    """
    weights = body.weights.detach().cpu().numpy()
    if weights.ndim != 2:
        raise ValueError("Expected the SMPL-X skinning weights (V, J)")
    names, table = _scores(weights)
    owner = table.argmax(axis=1)
    best = table.max(axis=1)
    return {name: np.flatnonzero((owner == index) & (best >= MIN_WEIGHT))
            for index, name in enumerate(names)}


def region_of_vertex(body):
    """Inverse map: vertex id -> region name, or None when unassigned."""
    weights = body.weights.detach().cpu().numpy()
    names, table = _scores(weights)
    owner = table.argmax(axis=1)
    best = table.max(axis=1)
    return {int(vertex): (names[int(index)] if best[int(vertex)] >= MIN_WEIGHT else None)
            for vertex in range(len(owner))}
