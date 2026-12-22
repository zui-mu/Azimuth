"""Course runtime input and output contracts."""

from __future__ import annotations

import json
from pathlib import Path

ARRAY_FIELDS = (
    "faces",
    "v1_pose",
    "v1_translation",
    "v1_packed",
    "v1_vertices",
    "v1_joints",
    "refined_pose",
    "refined_translation",
    "refined_packed",
    "refined_vertices",
    "refined_joints",
)
DECISION_FIELDS = ("mode", "chosen", "frozen_hand_route", "applied_route", "motion")


def validate_case_inputs(views: Path, furniture: Path):
    views, furniture = Path(views), Path(furniture)
    if not views.is_dir():
        raise ValueError(f"View directory is missing: {views}")
    if not furniture.is_file():
        raise ValueError(f"Furniture descriptor is missing: {furniture}")
    cameras = json.loads((views / "cameras.json").read_text(encoding="utf-8-sig"))
    if not isinstance(cameras, list) or len(cameras) != 3:
        raise ValueError(f"Expected three registered cameras in {views}")
    ids = [row.get("id") for row in cameras if isinstance(row, dict)]
    if len(set(ids)) != 3 or any(not isinstance(name, str) or not name for name in ids):
        raise ValueError(f"Camera IDs must be unique nonempty strings in {views}")
    for row in cameras:
        image = views / row["image"]
        if not image.is_file() or image.resolve().parent != (views / "images").resolve():
            raise ValueError(f"Registered RGB image is missing: {image}")
    if not (views / "registration.json").is_file():
        raise ValueError(f"Furniture registration is missing in {views}")
    return views.resolve(), furniture.resolve()


def validate_decision(decision: dict):
    missing = [field for field in DECISION_FIELDS if field not in decision]
    if missing:
        raise ValueError(f"Decision is missing fields: {missing}")
