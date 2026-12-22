"""Contact Gate dataset contract and exact tensor/anchor helper functions."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import torch

from training.models.contact_gate import FEATURES, ORDER


DATA_PATH = Path(__file__).resolve().with_name("contact_gate_data.json")


def read(path=DATA_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate(data):
    summary = {}
    for split, expected_groups, expected_per_class in (("new_train", 96, 32),
                                                       ("new_validation", 48, 16)):
        rows = data.get(split)
        if not isinstance(rows, list) or len(rows) != 2 * expected_groups:
            raise ValueError(f"Expected {2 * expected_groups} side rows in {split}")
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
        if not all(row["label"] in ORDER and len(row["features"]) == len(FEATURES) for row in rows):
            raise ValueError(f"Invalid label or feature width in {split}")
        if len({row["uid"] for row in rows}) != expected_groups:
            raise ValueError(f"Expected {expected_groups} unique groups in {split}")
        families = sorted({row["family"] for row in rows})
        summary[split] = {
            "rows": len(rows), "groups": len({row["uid"] for row in rows}),
            "active": len(active), "inactive": len(inactive),
            "active_by_class": dict(counts), "families": families,
            "family_count": len(families),
        }
    train_families = set(summary["new_train"]["families"])
    dev_families = set(summary["new_validation"]["families"])
    if train_families & dev_families:
        raise ValueError("Train and development families overlap")
    return summary


def tensors(rows):
    x = torch.tensor([row["features"] for row in rows], dtype=torch.float32)
    y = torch.tensor([ORDER.index(row["label"]) for row in rows], dtype=torch.long)
    active = torch.tensor([row["active"] for row in rows], dtype=torch.bool)
    return x, y, active


def train_anchors(x, y, active):
    low = torch.stack([x[active & (y == i), i].amax() for i in range(2)])
    high = torch.stack([x[active & (y != i), i].amin() for i in range(2)])
    if not bool((high > low).all()):
        raise ValueError("Train set does not support positive geometric margins")
    return (low + high) / 2., high - low
