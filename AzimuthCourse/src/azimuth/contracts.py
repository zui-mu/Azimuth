"""Course runtime input, output and stage contracts."""

from __future__ import annotations

import json
import os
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
STAGE_CONTRACTS = {
    "1_perception": {
        "inputs": "three registered RGB PNGs, cameras.json, registration.json",
        "outputs": "DWPose observations, fused visual evidence, local.pt corrected landmarks",
        "coordinate_system": "furniture metres plus pixel observations",
        "units": "metres, pixels, radians",
        "models": ["local.pt", "yolox_l.onnx", "dw-ll_ucoco_384.onnx"],
        "available": True,
        "failure_reasons": ["missing RGB", "camera/registration mismatch", "person not detected"],
    },
    "2_prediction": {
        "inputs": "three-view visual evidence, normalized cameras, CAD furniture",
        "outputs": "Unified v1 initial SMPL-X pose, vertices, joints, contact route",
        "coordinate_system": "SMPL-X native axis-angle and furniture-frame metres",
        "units": "metres, radians",
        "models": ["regress900.pt", "gate_240.pt", "decoder_30.pt"],
        "available": True,
        "failure_reasons": ["invalid evidence", "unexpected checkpoint identity"],
    },
    "3_search": {
        "inputs": "Unified v1 prediction, visual evidence, furniture, contact route",
        "outputs": "refined SMPL-X pose, mesh, joints, candidate decisions and fallback reason",
        "coordinate_system": "furniture-frame metres; SMPL-X native pose parameters",
        "units": "metres, radians, degrees in motion diagnostics",
        "models": ["regress900.pt", "decoder_30.pt", "Geometry Refiner v2"],
        "available": True,
        "failure_reasons": ["candidate rejected by guard", "no accepted improvement keeps v1"],
    },
    "4_evaluation": {
        "inputs": "fitted meshes, SMPL-X topology, CAD furniture",
        "outputs": "current geometric measurements and guard predicates",
        "coordinate_system": "furniture-frame metres",
        "units": "metres/millimetres, degrees",
        "models": ["shared collision/contact checks"],
        "available": True,
        "failure_reasons": ["non-finite mesh", "missing furniture field"],
    },
    "5_presentation": {
        "inputs": "run outputs, real RGB inputs and frontend observations",
        "outputs": "result files, visual comparisons, offline HTML report",
        "coordinate_system": "registered camera projection for display only",
        "units": "pixels for visualization; metrics retain native units",
        "models": ["none (display only)"],
        "available": True,
        "failure_reasons": ["missing output artifact", "projection outside image"],
    },
}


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


def project_root(course_dir: Path = None) -> Path:
    installed = Path(__file__).resolve().parents[2]
    if (installed / "configs/standalone.flag").is_file():
        return installed
    if os.environ.get("AZIMUTH_PROJECT_ROOT"):
        return Path(os.environ["AZIMUTH_PROJECT_ROOT"]).resolve()
    root = Path(course_dir).resolve() if course_dir else Path(__file__).resolve().parents[2]
    if root.parent.name == "azimuth-course" and root.parents[1].name == ".worktrees":
        return root.parents[2].resolve()
    if (root.parent / "AGENTS.md").is_file() and (root.parent / "SPEC.md").is_file():
        return root.parent.resolve()
    return root


SEALED_HISTORY_NAMES = (
    "course-1-extraction-20261222T034517Z",
    "course-2-training-20261222T063000Z",
)
PROTECTED_SOURCE_DIRS = ("assets", "data_generation", "experiments", "src", "configs", "training", "tests", "examples", "docs", "tools")


def validate_output_path(output_dir: Path, sprint_root: Path = None) -> Path:
    """Validate output destination before any expensive model execution."""
    root = Path(sprint_root) if sprint_root is not None else project_root(
        Path(__file__).resolve().parents[2])
    root = root.resolve()
    raw = Path(output_dir)
    if raw.is_symlink():
        raise ValueError(f"Output path must not be a symlink: {raw}")
    path = raw.resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Output directory must stay inside the project root {root}: {path}") from exc
    if not relative.parts:
        raise ValueError("Output directory cannot be the project root itself")
    if len(relative.parts) >= 2 and relative.parts[:2] in (("outputs", "training"), ("outputs", "archive")):
        raise ValueError(f"Output directory cannot write into historical outputs: {path}")
    if any(part in SEALED_HISTORY_NAMES for part in relative.parts):
        raise ValueError(f"Output directory cannot write into a sealed historical audit: {path}")
    if relative.parts[0] in PROTECTED_SOURCE_DIRS:
        raise ValueError(f"Output directory cannot be inside course source tree: {path}")
    for part in path.parents:
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"Output path must not traverse a symlink: {part}")
    if path.exists():
        raise ValueError(f"Output directory already exists and will not be overwritten: {path}")
    return path
