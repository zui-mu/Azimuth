"""Placement/1 skin attribution. Separate from the seat and sole landmark masks."""
import hashlib
import json

import numpy as np

from .skeleton import JOINT_COUNT


# Joint columns in Placement R1-A/R1-B order. First maximum wins.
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


def attribution(weights, faces):
    vertices, labels = ownership(weights, faces)
    groups = {key: np.flatnonzero(np.asarray(labels) == key) for key in REGIONS}
    details = dict(version="placement-skin/1", joint_columns=REGIONS, order=list(REGIONS),
                   minimum=.5, weights_sha256=hashlib.sha256(weights.tobytes()).hexdigest(),
                   mapping_sha256=hashlib.sha256(json.dumps([vertices, labels]).encode()).hexdigest(),
                   vertex_counts={k: vertices.count(k) for k in REGIONS},
                   face_counts={k: len(ids) for k, ids in groups.items()},
                   unassigned_vertices=[i for i, v in enumerate(vertices) if v == "unassigned"],
                   excluded_faces={k: [i for i, v in enumerate(labels) if v == k]
                                   for k in ("boundary", "unassigned")})
    return labels, groups, details
