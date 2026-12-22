"""Local Correction dataset contract, target reference, and pair construction.

Extracted from the historical Stage-1 training program. Real historical rows are
documented in docs/datasets.md; verification_rows provides a small deterministic
numerical fixture for zero-update parity tests.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

from azimuth.prediction.unified._core.local_calibration import (
    OUTPUTS,
    batch as inference_batch,
    source_geometry,
)
from training.models.local_correction import initial_geometry


SIDES = ("left", "right")
PELVIS_PRIOR_BANKS = ("bench", "bed")


def finite_array(value, shape):
    if value is None:
        return np.full(shape, np.nan)
    result = np.asarray(value, dtype=float)
    if result.shape != shape:
        raise ValueError(f"Unexpected geometry shape {result.shape}; expected {shape}")
    return result


def reference_geometry(row):
    pelvis = finite_array(row.get("pelvis_gt_m"), (3,))[2]
    normal = finite_array(row.get("palm_normal_gt"), (2, 3))
    norm = np.linalg.norm(normal, axis=-1)
    normal = np.where((norm > 0.1)[:, None],
                      normal / np.maximum(norm[:, None], 1e-9), np.nan)
    return {
        "foot_m": finite_array(row.get("foot_gt_m"), (4, 3)),
        "hand_m": finite_array(row.get("hand_gt_m"), (2, 4, 3)),
        "palm_normal": normal,
        "pelvis_z_m": np.asarray(pelvis),
    }


def batch_with_targets(rows, constants, *, mode="world_constant", device="cpu"):
    features = [source_geometry(row) for row in rows]
    initial = [initial_geometry(feature, constants, mode) for feature in features]

    def stack(values, dtype=torch.float32):
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)

    output = dict(
        x=stack([row["features"] for row in features]),
        foot_basis=stack([row["basis"] for row in features]),
        palm_basis=stack([row["palm_basis"] for row in features]),
        foot_reliable=stack([row["foot_reliable"] for row in features], torch.bool),
        palm_reliable=stack([row["palm_reliable"] for row in features], torch.bool),
        baseline={key: stack([coords[key] for coords in initial]) for key in OUTPUTS},
        coverage={key: stack([f["coverage"][key] for f in features], torch.bool) for key in OUTPUTS},
    )
    targets = [reference_geometry(row) for row in rows]
    output["target"] = {key: stack([target[key] for target in targets]) for key in OUTPUTS}
    return output


def contact_key(row):
    signature = (row.get("rail_contact"), row.get("thigh_contact"))
    return tuple(None if state is None else tuple(state) for state in signature)


def physical_pairs(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        explicit = row.get("pair_family")
        action = str(row.get("action", "")).lower()
        if explicit is None and action not in ("base", "planted", "both_planted", "left", "right",
                                               "left_lift", "right_lift"):
            continue
        key = (row["bank"], explicit or row["family"], row.get("furniture"),
               row.get("appearance"), contact_key(row))
        state = row.get("lift_side")
        if state is None and row.get("foot_state") is not None and any(row["foot_state"]):
            continue
        if state is None or state in SIDES:
            groups[key][state].append(index)
    pairs = []
    for group in groups.values():
        if len(group[None]) != 1:
            continue
        for side in SIDES:
            if len(group[side]) == 1:
                pairs.append((group[None][0], group[side][0]))
    return pairs


def hand_pairs(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if any(item is not None for item in contact_key(row)):
            groups[(row["bank"], row["family"], row.get("appearance"), row.get("furniture"))].append(index)
    pairs = []
    for indices in groups.values():
        for a, b in combinations(indices, 2):
            first, second = rows[a], rows[b]
            if contact_key(first) == contact_key(second):
                continue
            root = finite_array(first.get("pelvis_gt_m"), (3,)) - finite_array(second.get("pelvis_gt_m"), (3,))
            foot = finite_array(first.get("foot_gt_m"), (4, 3)) - finite_array(second.get("foot_gt_m"), (4, 3))
            if np.linalg.norm(root) <= 0.001 and np.linalg.norm(foot, axis=-1).max() <= 0.003:
                pairs.append((a, b))
    return pairs


def verification_rows(count=8, seed=37):
    """Deterministic geometry fixture (not historical data or labels)."""
    rng = np.random.default_rng(seed)
    rows = []
    base = np.array([[0.0, 0.0, 0.45], [0.0, -0.02, 0.42], [0.0, 0.02, 0.42],
                     [0.0, -0.04, 0.40], [0.0, 0.04, 0.40], [0.0, 0.0, 0.25],
                     [0.0, -0.08, 0.20], [0.0, 0.08, 0.20], [0.0, -0.05, 0.45],
                     [0.0, 0.05, 0.45], [0.0, -0.1, 0.5], [0.0, 0.1, 0.5],
                     [-0.05, -0.12, 0.42], [0.05, -0.12, 0.42], [-0.12, -0.15, 0.40],
                     [0.12, -0.15, 0.40], [-0.14, -0.18, 0.38], [0.14, -0.18, 0.38],
                     [-0.18, -0.2, 0.37], [0.18, -0.2, 0.37], [-0.17, -0.21, 0.35],
                     [0.17, -0.21, 0.35]], dtype=float)
    for index in range(count):
        points = base + rng.normal(0.0, 0.006, base.shape)
        quality = np.ones((22, 4), dtype=float)
        quality[:, 1] = 0.7
        hands = points[[20, 21]]
        hand_gt = np.zeros((2, 4, 3), dtype=float)
        hand_gt[:, 0] = hands
        hand_gt[:, 1:] = hands[:, None, :] + np.array([0.0, 0.02, 0.0])
        foot_gt = points[:4].copy()
        pelvis = points[8:10].mean(0) + np.array([0.0, 0.0, 0.01])
        normal = np.tile(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]), (1, 1))
        rows.append({
            "id": f"fixture_{index}", "anchor": f"fixture_{index}", "bank": "bench" if index % 2 == 0 else "hard_chair",
            "family": f"fixture_family_{index % 4}", "appearance": "plain", "action": "base",
            "camera_ids": ["01", "02", "03"],
            "camera_centers_furniture_m": {"01": [0.0, -1.2, 0.8], "02": [1.0, -0.8, 0.8],
                                           "03": [-1.0, -0.8, 0.8]},
            "points_m": points.tolist(), "quality": quality.tolist(),
            "seat_z_m": 0.42, "floor_z_m": 0.0,
            "fused_diagnostics": None,
            "foot_gt_m": foot_gt.tolist(), "hand_gt_m": hand_gt.tolist(),
            "palm_normal_gt": normal.tolist(), "pelvis_gt_m": pelvis.tolist(),
        })
    return rows


def data_summary(rows):
    return {
        "rows": len(rows),
        "banks": sorted({row["bank"] for row in rows}),
        "families": sorted({row["family"] for row in rows}),
        "feature_width": 211,
    }
