"""Contact Gate dataset contract, strict validation, tensors, and anchor fitting."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path

import torch

from training.models.contact_gate import FEATURES, ORDER


DATA_PATH = Path(__file__).resolve().with_name("contact_gate_data.json")
SIDES = ("left", "right")
FEATURE_WIDTH = len(FEATURES)
EXPECTED_COUNTS = {"new_train": (96, 32, 8), "new_validation": (48, 16, 4)}


def read(path=DATA_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _validate_feature_vector(row, split):
    features = row.get("features")
    if not isinstance(features, (list, tuple)) or len(features) != FEATURE_WIDTH:
        raise ValueError(f"Invalid feature width in {split}/{row.get('uid')}")
    values = []
    for value in features:
        if type(value) not in (int, float) or not isfinite(float(value)):
            raise ValueError(f"Nonfinite or nonnumeric feature in {split}/{row.get('uid')}")
        values.append(float(value))
    if values[0] < 0.0 or values[1] < 0.0:
        raise ValueError(f"Negative metric distance feature in {split}/{row.get('uid')}")
    if not 0.0 <= values[2] <= 1.0 or not 0.0 <= values[3] <= 1.0:
        raise ValueError(f"Feature fraction/confidence outside [0,1] in {split}/{row.get('uid')}")
    if values[4] not in (0.0, 1.0):
        raise ValueError(f"normal_available must be 0 or 1 in {split}/{row.get('uid')}")
    if not -1.0 <= values[5] <= 1.0:
        raise ValueError(f"canonical_normal_down outside [-1,1] in {split}/{row.get('uid')}")
    return values


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Gate data must be a mapping")
    summary = {}
    for split, (expected_groups, expected_per_class, expected_families) in EXPECTED_COUNTS.items():
        rows = data.get(split)
        if not isinstance(rows, list) or len(rows) != 2 * expected_groups:
            raise ValueError(f"Expected {2 * expected_groups} side rows in {split}")
        by_uid = defaultdict(list)
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Gate row {index} in {split} is not a mapping")
            required = ("uid", "family", "appearance", "side", "active", "label", "valid", "camera_ids", "features")
            if any(key not in row for key in required):
                raise ValueError(f"Gate row {index} in {split} is missing required fields")
            if not isinstance(row["uid"], str) or not row["uid"]:
                raise ValueError(f"Invalid Gate UID in {split}")
            if not isinstance(row["family"], str) or not row["family"]:
                raise ValueError(f"Invalid Gate family in {split}")
            if not isinstance(row["appearance"], str) or not row["appearance"]:
                raise ValueError(f"Invalid Gate appearance in {split}")
            if row["side"] not in SIDES:
                raise ValueError(f"Invalid Gate side in {split}: {row['side']!r}")
            if type(row["active"]) is not bool or type(row["valid"]) is not bool:
                raise ValueError(f"Gate active/valid must be Boolean in {split}/{row['uid']}")
            if row["label"] not in ORDER:
                raise ValueError(f"Invalid Gate label in {split}/{row['uid']}: {row['label']!r}")
            camera_ids = row["camera_ids"]
            if (not isinstance(camera_ids, list) or len(camera_ids) != 3
                    or not all(isinstance(name, str) and name for name in camera_ids)
                    or len(set(camera_ids)) != 3):
                raise ValueError(f"Invalid Gate camera triplet in {split}/{row['uid']}")
            _validate_feature_vector(row, split)
            by_uid[row["uid"]].append(row)
        if len(by_uid) != expected_groups:
            raise ValueError(f"Expected {expected_groups} unique groups in {split}")
        for uid, members in by_uid.items():
            if len(members) != 2 or {row["side"] for row in members} != set(SIDES):
                raise ValueError(f"Gate group {uid} in {split} must have exactly one left and one right row")
            active_members = [row for row in members if row["active"]]
            inactive_members = [row for row in members if not row["active"]]
            if len(active_members) != 1 or len(inactive_members) != 1:
                raise ValueError(f"Gate group {uid} in {split} must have one active and one inactive hand")
            if inactive_members[0]["label"] != "free":
                raise ValueError(f"Inactive control must be free in {split}/{uid}")
            if not active_members[0]["valid"]:
                raise ValueError(f"Every active side must have valid features in {split}/{uid}")
        active = [row for row in rows if row["active"]]
        inactive = [row for row in rows if not row["active"]]
        if len(active) != expected_groups or len(inactive) != expected_groups:
            raise ValueError(f"Balanced active/inactive sides required in {split}")
        counts = Counter(row["label"] for row in active)
        if dict(counts) != {state: expected_per_class for state in ORDER}:
            raise ValueError(f"Unexpected active class counts in {split}: {dict(counts)}")
        if not all(row["valid"] for row in active):
            raise ValueError(f"Every active side must have valid features in {split}")
        if not all(row["label"] == "free" for row in inactive):
            raise ValueError(f"Inactive control must be free in {split}")
        families = sorted({row["family"] for row in rows})
        if len(families) != expected_families:
            raise ValueError(f"Expected {expected_families} families in {split}, got {len(families)}")
        summary[split] = {
            "rows": len(rows), "groups": len(by_uid),
            "active": len(active), "inactive": len(inactive),
            "active_by_class": dict(counts), "families": families,
            "family_count": len(families),
            "invalid_inactive": sum(not row["valid"] for row in inactive),
            "appearance_counts": dict(Counter(row["appearance"] for row in rows)),
            "side_counts": dict(Counter(row["side"] for row in rows)),
        }
    train_families = set(summary["new_train"]["families"])
    dev_families = set(summary["new_validation"]["families"])
    if train_families & dev_families:
        raise ValueError("Train and development families overlap")
    return summary


def tensors(rows):
    x = torch.tensor([row["features"] for row in rows], dtype=torch.float32)
    if tuple(x.shape) != (len(rows), FEATURE_WIDTH) or not bool(torch.isfinite(x).all()):
        raise ValueError("Invalid or nonfinite Contact Gate feature tensor")
    y = torch.tensor([ORDER.index(row["label"]) for row in rows], dtype=torch.long)
    active = torch.tensor([row["active"] for row in rows], dtype=torch.bool)
    return x, y, active


def train_anchors(x, y, active):
    low = torch.stack([x[active & (y == i), i].amax() for i in range(2)])
    high = torch.stack([x[active & (y != i), i].amin() for i in range(2)])
    if not bool(torch.isfinite(low).all() and torch.isfinite(high).all() and (high > low).all()):
        raise ValueError("Train set does not support positive geometric margins")
    anchors = (low + high) / 2.
    margins = high - low
    if not bool((margins > 0).all()):
        raise ValueError("Contact Gate margins must be positive")
    return anchors, margins
