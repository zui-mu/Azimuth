"""Local Correction dataset contract, target reference, and pair construction.

Extracted from the historical Stage-1 training program. Real historical rows are
documented in docs/datasets.md; verification_rows provides a small deterministic
numerical fixture for zero-update parity tests.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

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
POINT_NAMES = (
    "left_heel", "left_forefoot", "right_heel", "right_forefoot",
    "left_ankle", "right_ankle", "left_knee", "right_knee", "left_hip", "right_hip",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_body_wrist", "right_body_wrist", "left_hand_wrist", "right_hand_wrist",
    "left_index_mcp", "right_index_mcp", "left_pinky_mcp", "right_pinky_mcp",
)
PATCHES = ("heel", "radial", "ulnar")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_paths(path):
    path = Path(path)
    if path.is_dir():
        return sorted(path.glob("*.json"))
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"Local training rows path does not exist: {path}")


def receipts(path):
    return [{"path": str(item.resolve()),
             "sha256": sha256(item.read_bytes()).hexdigest()}
            for item in json_paths(path)]


def _calibration_record(path, expected_sha):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Local training calibration input: {path}")
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha:
        raise ValueError(f"Calibration input hash mismatch: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _validate_camera_centers(row):
    camera_ids = list(row.get("camera_ids", ()))
    centers = row.get("camera_centers_furniture_m")
    if not isinstance(centers, dict) or not set(centers) <= set(camera_ids):
        raise ValueError(f"Invalid camera_centers_furniture_m for row {row.get('id')}")
    for key, value in centers.items():
        array = np.asarray(value, dtype=float)
        if array.shape != (3,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid camera center {key} for row {row.get('id')}")
    return row


def attach_camera_centers(row, *, data_root):
    """Resolve camera centers in furniture metres from explicit row calibration receipts."""
    if not data_root:
        raise ValueError(
            "Local training rows require --data-root to resolve cameras.json/registration.json "
            "when camera_centers_furniture_m is absent")
    root = Path(data_root).resolve()
    camera_ids = list(row.get("camera_ids", ()))
    if len(camera_ids) != 3 or len(set(camera_ids)) != 3:
        raise ValueError(f"Expected three unique camera IDs for row {row.get('id')}")
    stamps = {Path(item["path"]).as_posix(): item["sha256"] for item in row.get("inputs", [])}
    anchor = Path(row.get("anchor", ""))
    camera_rel = (anchor / "cameras.json").as_posix()
    registration_rel = (anchor / "registration.json").as_posix()
    if camera_rel not in stamps:
        # Preserve the historical Stage-1 contract for rows without frozen camera
        # calibration receipts: elevation features receive an empty center map.
        row = dict(row)
        row["camera_centers_furniture_m"] = {}
        return row
    camera_path = (root / camera_rel).resolve()
    registration_path = (root / registration_rel).resolve()
    for path in (camera_path, registration_path):
        if not path.is_relative_to(root):
            raise ValueError(f"Calibration input escapes explicit data root: {path}")
    cameras = _calibration_record(camera_path, stamps[camera_rel])
    if registration_rel in stamps:
        registration = _calibration_record(registration_path, stamps[registration_rel])
        world = np.asarray(registration["world_from_furniture"], dtype=float)
        if world.shape != (4, 4) or not np.isfinite(world).all():
            raise ValueError(f"Invalid furniture registration in {registration_path}")
    else:
        world = np.eye(4)
    centers = {}
    for camera in cameras:
        if camera.get("id") not in camera_ids:
            continue
        rotation = np.asarray(camera["R"], dtype=float).reshape(3, 3)
        translation = np.asarray(camera["t"], dtype=float).reshape(3)
        if not (np.isfinite(rotation).all() and np.isfinite(translation).all()):
            raise ValueError(f"Nonfinite camera calibration for {camera.get('id')}")
        center_world = -rotation.T @ translation
        centers[camera["id"]] = world[:3, :3].T @ (center_world - world[:3, 3])
    if set(centers) != set(camera_ids):
        raise ValueError(f"Calibration lacks frozen view IDs for {row.get('id')}")
    row = dict(row)
    row["camera_centers_furniture_m"] = centers
    return row


def load_rows(path, *, data_root=None, verify_calibration=True):
    """Load frozen Local training/validation rows with explicit calibration root."""
    rows = []
    for source in json_paths(path):
        record = _read_json(source)
        if isinstance(record, list):
            raw_rows = record
        elif "rows" in record:
            if list(record.get("point_names", POINT_NAMES)) != list(POINT_NAMES):
                raise ValueError(f"Conflicting landmark order in {source}")
            raw_rows = record["rows"]
        elif {"points_m", "quality"}.issubset(record):
            raw_rows = [record]
        else:
            if Path(path).is_dir():
                continue
            raise ValueError(f"Unrecognized Local row file: {source}")
        for raw in raw_rows:
            if list(raw.get("point_names", POINT_NAMES)) != list(POINT_NAMES):
                raise ValueError(f"Inconsistent landmark order in {source}")
            row = dict(raw)
            row["points_m"] = finite_array(row["points_m"], (22, 3))
            row["quality"] = finite_array(row["quality"], (22, 4))
            if not np.isfinite([row.get("seat_z_m"), row.get("floor_z_m")]).all():
                raise ValueError(f"Missing finite seat/floor in {source}")
            if "camera_centers_furniture_m" in row and not verify_calibration:
                _validate_camera_centers(row)
            elif "camera_centers_furniture_m" in row and not row.get("inputs"):
                _validate_camera_centers(row)
            else:
                row = attach_camera_centers(row, data_root=data_root)
            rows.append(row)
    if not rows:
        raise ValueError(f"No Local rows found in {path}")
    keys = [(row["id"], row["anchor"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate (id, anchor) in {path}")
    return rows


def validate_split_identity(train_rows, validation_rows):
    """Check that train/validation share no families, poses or RGB inputs."""
    def values(rows, field):
        return {row.get(field) for row in rows if row.get(field) is not None}
    def image_hashes(rows):
        result = set()
        for row in rows:
            for item in row.get("images", []):
                if item.get("sha256"):
                    result.add(item["sha256"])
            for item in row.get("inputs", []):
                if str(item.get("path", "")).lower().endswith(".png") and item.get("sha256"):
                    result.add(item["sha256"])
        return result
    overlap = {
        "families": sorted(values(train_rows, "family") & values(validation_rows, "family")),
        "pose_hashes": sorted(values(train_rows, "numeric_pose_sha256") & values(validation_rows, "numeric_pose_sha256")),
        "pose_anchors": sorted(values(train_rows, "pose_anchor") & values(validation_rows, "pose_anchor")),
        "image_hashes": sorted(image_hashes(train_rows) & image_hashes(validation_rows)),
        "anchors": sorted(values(train_rows, "anchor") & values(validation_rows, "anchor")),
    }
    if any(overlap.values()):
        raise ValueError(f"Local train/validation identity overlap: {overlap}")
    return overlap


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


def fit_constants(rows):
    """Fit train-only world/local constants exactly as the historical Stage-1 contract."""
    if not rows:
        raise ValueError("Constants require training rows")
    sizes = {"foot_m": (4, 3), "hand_m": (2, 4, 3), "palm_normal": (2, 3), "pelvis_z_m": ()}
    sums = {kind: {key: np.zeros(sizes[key]) for key in OUTPUTS} for kind in ("world", "local")}
    counts = {key: np.zeros(sizes[key][:-1], dtype=int) for key in OUTPUTS}
    for row in rows:
        feature, target = source_geometry(row), reference_geometry(row)
        for key in OUTPUTS:
            if key == "pelvis_z_m" and row["bank"] not in PELVIS_PRIOR_BANKS:
                continue
            point = key != "pelvis_z_m"
            usable = feature["coverage"][key] & (
                np.isfinite(target[key]).all(-1) if point else np.isfinite(target[key]))
            counts[key] += usable
            delta = np.where(usable[..., None] if point else usable, target[key] - feature["raw"][key], 0.)
            sums["world"][key] += delta
            sums["local"][key] += _rotate_numpy(key, delta, feature, transpose=True)
    averages = {}
    for kind, values in sums.items():
        averages[kind] = {}
        for key, value in values.items():
            n = np.maximum(counts[key], 1)
            averages[kind][key] = (value / (n[..., None] if key != "pelvis_z_m" else n)).tolist()
    return {
        "offsets": averages,
        "counts": {key: value.tolist() for key, value in counts.items()},
        "n_train": len(rows),
        "pelvis_fit_banks": list(PELVIS_PRIOR_BANKS),
        "seed": 37,
    }


def _rotate_numpy(key, delta, feature, *, transpose=False):
    if key == "pelvis_z_m":
        return delta
    frame = feature["basis"] if key == "foot_m" else feature["palm_basis"]
    if transpose:
        frame = frame.swapaxes(-1, -2)
    if key == "hand_m":
        frame = frame[:, None]
    return (frame @ delta[..., None]).squeeze(-1)


def dataset_stats(rows):
    """Deterministic coverage/identity summary for Local training or validation rows."""
    stats = {
        "rows": len(rows),
        "unique_id_anchor": len({(row["id"], row["anchor"]) for row in rows}),
        "unique_pose_sha256": len({row.get("numeric_pose_sha256") for row in rows}),
        "unique_pose_anchors": len({row.get("pose_anchor", row.get("furniture", "") + "::" + row["id"]) for row in rows}),
        "families": len({row["family"] for row in rows}),
        "banks": {},
        "actions": {},
        "appearances": {},
        "same_pose_multi_appearance_groups": 0,
        "same_pose_extra_rows": 0,
        "observed_point_missing_rates": {},
        "supervision_valid": {},
        "pairs": len(physical_pairs(rows)),
        "palm_pairs": len(hand_pairs(rows)),
    }
    from collections import Counter
    stats["banks"] = dict(Counter(row.get("bank") for row in rows))
    stats["actions"] = dict(Counter(row.get("action") for row in rows))
    stats["appearances"] = dict(Counter(row.get("appearance") for row in rows))
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("pose_anchor", row.get("furniture", "") + "::" + row["id"])].append(row)
    stats["same_pose_multi_appearance_groups"] = sum(1 for group in groups.values() if len(group) > 1)
    stats["same_pose_extra_rows"] = sum(len(group) - 1 for group in groups.values())
    valid_counts = np.zeros(22, dtype=int)
    supervision_counts = {key: 0 for key in OUTPUTS}
    supervision_totals = {"foot_m": 4, "hand_m": 8, "palm_normal": 2, "pelvis_z_m": 1}
    for row in rows:
        quality = np.asarray(row["quality"], dtype=float)
        valid_counts += (quality[:, 0] > 0.5).astype(int)
        feature, target = source_geometry(row), reference_geometry(row)
        for key in OUTPUTS:
            finite = np.isfinite(target[key]).all(-1) if key != "pelvis_z_m" else np.isfinite(target[key])
            usable = feature["coverage"][key] & finite
            supervision_counts[key] += int(np.sum(usable))
    stats["observed_point_missing_rates"] = {
        name: float(1.0 - valid_counts[index] / max(len(rows), 1))
        for index, name in enumerate(POINT_NAMES)
    }
    stats["supervision_valid"] = {
        key: {"valid": supervision_counts[key], "total": supervision_totals[key] * len(rows),
              "rate": supervision_counts[key] / max(supervision_totals[key] * len(rows), 1)}
        for key in OUTPUTS
    }
    return stats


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


def sample_batch_indices(rng, row_count, pairs, palm_pairs, batch_size=16):
    """Reproduce historical Stage-1 sampling order and return rebuilt batch pair positions."""
    ids = rng.choice(row_count, size=min(batch_size, row_count), replace=False).tolist()
    for sampling_group in (pairs, palm_pairs):
        if sampling_group:
            for group_i in rng.choice(len(sampling_group), size=min(2, len(sampling_group)), replace=False):
                ids.extend(index for index in sampling_group[group_i] if index not in ids)
    positions = {source: place for place, source in enumerate(ids)}
    batch_pairs = [(positions[a], positions[b]) for a, b in pairs if a in positions and b in positions]
    batch_palm = [(positions[a], positions[b]) for a, b in palm_pairs if a in positions and b in positions]
    return ids, batch_pairs, batch_palm
