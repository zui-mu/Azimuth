"""Course-8.1 Pose Regression real dataset, sampler, and batch preparation.

Only explicit allowed splits are loaded: old_train/old_validation from the
frozen Stage-1 geometry cache and new_train/new_validation from the Unified
contact manifest.  Held-out, blind, AI, and private splits are never opened.
Reference poses enter supervision/independent scoring only; model inputs are
RGB triplets, calibrated cameras, CAD geometry, and frozen visual evidence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from azimuth.core.assets import asset_path
from azimuth.prediction.unified._core.body import BodyModel, MODEL_TO_CHAIR
from azimuth.prediction.unified._core.case import decode_camera
from azimuth.prediction.unified._core.contact_data import load_inputs, read, read_triplet
from azimuth.prediction.unified._core.geometry_pilot import parameters
from azimuth.prediction.unified._core.mesh_training import MeshTraining
from azimuth.prediction.unified._core.pose_train import EVAL_JOINTS
from azimuth.prediction.unified._core.pose_net import pack_pose
from azimuth.prediction.unified._core.upper_model import UpperPose
from training.losses.pose_regression_loss import project_joints, reconstruct_joints
from training.losses.upper_surface_training import UpperSurfaceContact

SIDES = ("left", "right")
CAMERAS = [0, 1, 2]
IMAGE_SIZE = (160, 120)
ALLOWED_SPLITS = ("old_train", "old_validation", "new_train", "new_validation")
EXPECTED_ROWS = {"old_train": 531, "new_train": 96, "old_validation": 123, "new_validation": 48}
POSE_SLICES = {
    "global_orient": slice(0, 1),
    "body_pose": slice(1, 22),
    "jaw_pose": slice(22, 23),
    "leye_pose": slice(23, 24),
    "reye_pose": slice(24, 25),
    "left_hand_pose": slice(25, 40),
    "right_hand_pose": slice(40, 55),
}
EVIDENCE_KEYS = ("foot_xyz_m", "foot_valid", "hand_xyz_m", "hand_valid",
                 "palm_normal", "palm_normal_valid", "pelvis_z_m", "pelvis_valid",
                 "foot_confidence", "hand_confidence", "palm_normal_confidence", "pelvis_confidence")
NEW_SPLIT_NAMES = {"train": "new_train", "val": "new_validation", "validation": "new_validation"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_inside(path, root):
    resolved = (Path(root) / Path(path)).resolve()
    root = Path(root).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Input path escapes explicit data root: {path}")
    return resolved


def _relative(path, root):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def contact_flags(values, known=None):
    if values is not None and (len(values) != 2 or any(type(val) is not bool and val is not None for val in values)):
        raise ValueError("Contact flags must be booleans/null for left and right")
    if known is not None and (len(known) != 2 or any(type(val) is not bool for val in known)):
        raise ValueError("Contact-known masks must be booleans for left and right")
    observed = (False, False) if values is None else tuple(flag is not None for flag in values)
    defined = observed if known is None else tuple(a and b for a, b in zip(observed, known, strict=True))
    return (False, False) if values is None else tuple(bool(x) for x in values), defined


def load_pose_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        if np.any(archive["betas"]) or np.any(archive["expression"]):
            raise ValueError("Expected fixed neutral SMPL-X shape and expression.")
        if archive["use_pca"].item() or not archive["flat_hand_mean"].item():
            raise ValueError("Expected literal hand axis-angles without PCA basis or mean offset.")
        if not np.array_equal(archive["model_to_chair"], MODEL_TO_CHAIR):
            raise ValueError("Unexpected model-to-chair axis conversion.")
        pose = np.empty((55, 3), dtype=np.float32)
        for name, indices in POSE_SLICES.items():
            pose[indices] = archive[name].reshape(pose[indices].shape)
        translation = np.asarray(archive["transl"], dtype=np.float32).reshape(3)
    if not (np.isfinite(pose).all() and np.isfinite(translation).all()):
        raise ValueError("Pose and translation must be finite.")
    return pose, translation


def numeric_pose_signature(pose, translation):
    return sha256(b"".join(np.round(array.astype(np.float64), 7).tobytes()
                           for array in (np.asarray(pose)[:22], np.asarray(translation)))).hexdigest()


def manifest_pose_signature(pose, translation):
    return sha256(np.asarray(pose, dtype=np.float32).tobytes()
                  + np.asarray(translation, dtype=np.float32).tobytes()).hexdigest()


def bank_for(furniture, source=None):
    asset = read_json(furniture)
    if source in ("hard_chair", "armchair", "bench", "bed"):
        return source
    if Path(furniture).name == "chair.json":
        return "hard_chair"
    kind = asset.get("kind", asset.get("id", "")).lower()
    for name in ("armchair", "bench", "bed"):
        if name in kind or name in asset.get("id", "").lower():
            return name
    raise ValueError(f"Unsupported furniture kind {kind}: {furniture}")


def category(asset, sample):
    if "armrests" in asset:
        return "armchair"
    key = Path(sample.furniture).as_posix().lower()
    if "bench" in key:
        return "bench"
    if "bed" in key:
        return "bed"
    return "hard_chair"


@dataclass(frozen=True)
class RegressionSample:
    name: str
    id: str
    uid: str
    family: str
    source: str
    bank: str
    split: str
    action: str
    appearance: str
    views: Path
    furniture: Path
    pose: Path
    camera_ids: tuple
    rail_contact: tuple
    thigh_contact: tuple
    rail_known: tuple
    thigh_known: tuple
    hand_state: str | None
    hand_side: str | None
    lift_side: str | None
    pose_anchor: str
    numeric_pose_sha256: str
    image_hashes: tuple
    input_receipts: tuple
    mesh: Path | None = None


def _sample_from_record(record, split, root, *, source=None, verify=True):
    anchor = _resolve_inside(record["anchor"], root)
    furniture = _resolve_inside(record["furniture"], root)
    pose_path = _resolve_inside(record["pose"], root)
    if verify:
        for item in record.get("inputs", ()):
            target = _resolve_inside(item["path"], root)
            if not target.is_file():
                raise FileNotFoundError(f"Missing training input: {target}")
            if file_sha(target) != item["sha256"]:
                raise ValueError(f"Training input hash mismatch: {item['path']}")
    pose, translation = load_pose_npz(pose_path)
    actual_pose = numeric_pose_signature(pose, translation)
    if verify and record.get("numeric_pose_sha256") is not None and actual_pose != record["numeric_pose_sha256"]:
        raise ValueError(f"Numeric reference pose differs: {record['id']}")
    rail, rail_known = contact_flags(record.get("rail_contact"), record.get("rail_known"))
    thigh, thigh_known = contact_flags(record.get("thigh_contact"), record.get("thigh_known"))
    if record.get("lift_side") not in (None, *SIDES):
        raise ValueError(f"Unknown lift side: {record['id']}")
    if record.get("hand_side") not in (None, *SIDES):
        raise ValueError(f"Unknown labeled hand side: {record['id']}")
    images = tuple((item["path"], item["sha256"]) for item in record.get("images", ()))
    relative_anchor = _relative(anchor, root)
    uid = f"{record['id']}::{relative_anchor}"
    bank = bank_for(furniture, record.get("bank") if source is None else source)
    return RegressionSample(
        name=record["id"], id=record["id"], uid=uid, family=record["family"],
        source=source if source is not None else bank, bank=bank, split=split,
        action=record.get("action", "input"), appearance=record.get("appearance", "original"),
        views=anchor, furniture=furniture, pose=pose_path,
        camera_ids=tuple(record.get("camera_ids", ())),
        rail_contact=rail, thigh_contact=thigh, rail_known=rail_known, thigh_known=thigh_known,
        hand_state=record.get("hand_state"), hand_side=record.get("hand_side"),
        lift_side=record.get("lift_side"),
        pose_anchor=record.get("pose_anchor", f"{_relative(furniture, root)}::{record.get('case', record['id'])}"),
        numeric_pose_sha256=actual_pose,
        image_hashes=images, input_receipts=tuple(record.get("inputs", ())),
    )


def _stage1_row(record, split, root, *, source=None, verify=True):
    if "anchor" not in record or "furniture" not in record or "pose" not in record:
        raise ValueError("Stage-1 row lacks anchor/furniture/pose")
    group = "train" if split == "old_train" else "validation"
    native = record.get("anchor", "").split("/")
    if group not in native:
        # Anchor paths need not contain the split folder name; only content matters.
        pass
    views = _resolve_inside(record["anchor"], root)
    furniture = _resolve_inside(record["furniture"], root)
    pose_path = _resolve_inside(record["pose"], root)
    if verify:
        for item in record.get("inputs", ()):
            target = _resolve_inside(item["path"], root)
            if not target.is_file():
                raise FileNotFoundError(f"Missing training input: {target}")
            if file_sha(target) != item["sha256"]:
                raise ValueError(f"Training input hash mismatch: {item['path']}")
    pose, translation = load_pose_npz(pose_path)
    actual_pose = numeric_pose_signature(pose, translation)
    if verify and record.get("numeric_pose_sha256") is not None and actual_pose != record["numeric_pose_sha256"]:
        raise ValueError(f"Numeric reference pose differs: {record['id']}")
    rail, rail_known = contact_flags(record.get("rail_contact"), record.get("rail_known"))
    thigh, thigh_known = contact_flags(record.get("thigh_contact"), record.get("thigh_known"))
    if record.get("lift_side") not in (None, *SIDES):
        raise ValueError(f"Unknown lift side: {record['id']}")
    if record.get("hand_side") not in (None, *SIDES):
        raise ValueError(f"Unknown labeled hand side: {record['id']}")
    images = tuple((item["path"], item["sha256"]) for item in record.get("images", ()))
    relative_anchor = _relative(views, root)
    uid = f"{record['id']}::{relative_anchor}"
    bank = bank_for(furniture, record.get("bank") if source is None else source)
    return RegressionSample(
        name=record["id"], id=record["id"], uid=uid, family=record["family"],
        source=source if source is not None else bank, bank=bank, split=split,
        action=record.get("action", "input"), appearance=record.get("appearance", "original"),
        views=views, furniture=furniture, pose=pose_path,
        camera_ids=tuple(record.get("camera_ids", ())),
        rail_contact=rail, thigh_contact=thigh, rail_known=rail_known, thigh_known=thigh_known,
        hand_state=record.get("hand_state"), hand_side=record.get("hand_side"),
        lift_side=record.get("lift_side"),
        pose_anchor=record.get("pose_anchor", f"{_relative(furniture, root)}::{record['id']}"),
        numeric_pose_sha256=actual_pose,
        image_hashes=images, input_receipts=tuple(record.get("inputs", ())),
    )


def _new_manifest_record(raw, root, verify=True):
    views = _resolve_inside(raw["views"], root)
    furniture = _resolve_inside(raw["furniture"], root)
    pose_path = _resolve_inside(raw["pose"], root)
    if not views.is_dir() or not furniture.is_file() or not pose_path.is_file():
        raise FileNotFoundError(f"Missing new-split input for {raw['id']}")
    camera_ids = raw.get("camera_ids")
    if not isinstance(camera_ids, list) or len(camera_ids) != 3 or len(set(camera_ids)) != 3:
        raise ValueError(f"Invalid new-split camera triplet: {raw['id']}")
    if verify:
        if file_sha(views / "cameras.json") != raw["cameras_sha256"]:
            raise ValueError(f"New camera hash mismatch: {raw['id']}")
        if (views / "registration.json").is_file() and file_sha(views / "registration.json") != raw.get("registration_sha256"):
            raise ValueError(f"New registration hash mismatch: {raw['id']}")
        for rel, digest in raw.get("image_sha256", {}).items():
            if file_sha(views / rel) != digest:
                raise ValueError(f"New image hash mismatch {raw['id']}: {rel}")
        receipts = raw.get("receipts", ())
        pose_stamp = next((item for item in receipts if Path(item["path"]) == pose_path.relative_to(root)), None)
        if pose_stamp is None:
            pose_stamp = next((item for item in receipts if Path(item["path"]).resolve() == pose_path.resolve()), None)
        if pose_stamp is None:
            raise ValueError(f"Pose absent from new reference receipts: {raw['id']}")
        if file_sha(pose_path) != pose_stamp["sha256"]:
            raise ValueError(f"New reference pose receipt mismatch: {raw['id']}")
    pose, translation = load_pose_npz(pose_path)
    actual_pose = manifest_pose_signature(pose, translation)
    if verify and raw.get("pose_sha256") is not None and actual_pose != raw["pose_sha256"]:
        raise ValueError(f"Numeric reference pose differs: {raw['id']}")
    rail, rail_known = contact_flags(raw.get("rail_contact"), raw.get("rail_known"))
    thigh, thigh_known = contact_flags(raw.get("thigh_contact"), raw.get("thigh_known"))
    relative_anchor = _relative(views, root)
    return dict(
        id=raw["id"], family=raw["family"], bank=bank_for(furniture, raw.get("bank")),
        action=raw.get("action", "input"), appearance=raw.get("appearance", "plain"),
        anchor=relative_anchor, views=raw["views"], furniture=raw["furniture"], pose=raw["pose"],
        camera_ids=tuple(camera_ids), pose_anchor=f"{_relative(furniture, root)}::{raw.get('case', raw['id'])}",
        numeric_pose_sha256=actual_pose, rail_contact=rail, thigh_contact=thigh,
        rail_known=rail_known, thigh_known=thigh_known, hand_state=raw.get("hand_state"),
        hand_side=raw.get("hand_side"), lift_side=raw.get("lift_side"),
        inputs=raw.get("inputs", ()), images=raw.get("images", ()),
        pose_stamp=pose_stamp if verify else None)


def _load_new_split(manifest, split, root, verify=True):
    data = read_json(manifest)
    rows = data.get("examples", data.get("rows")) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("Manifest must contain an examples/rows list")
    wanted = ["train"] if split == "new_train" else ["val", "validation"]
    selected = [raw for raw in rows if raw.get("split") in wanted]
    result = []
    for raw in selected:
        record = _new_manifest_record(raw, root, verify=verify)
        pose_anchor = record["pose_anchor"]
        input_receipts = []
        if verify:
            input_receipts.extend((item["path"], item["sha256"]) for item in raw.get("inputs", ()) if isinstance(item, dict) and "path" in item)
        result.append(RegressionSample(
            name=record["id"], id=record["id"], uid=f"{record['id']}::{record['anchor']}",
            family=record["family"], source=record["bank"], bank=record["bank"], split=split,
            action=record["action"], appearance=record["appearance"],
            views=(Path(root) / record["views"]).resolve(),
            furniture=(Path(root) / record["furniture"]).resolve(), pose=(Path(root) / record["pose"]).resolve(),
            camera_ids=record["camera_ids"], rail_contact=record["rail_contact"],
            thigh_contact=record["thigh_contact"], rail_known=record["rail_known"], thigh_known=record["thigh_known"],
            hand_state=record["hand_state"], hand_side=record["hand_side"], lift_side=record["lift_side"],
            pose_anchor=pose_anchor, numeric_pose_sha256=record["numeric_pose_sha256"],
            image_hashes=tuple((item["path"], item["sha256"]) for item in raw.get("images", ())),
            input_receipts=tuple(input_receipts),
        ))
    return result


def load_stage1_split(stage1_root, split, root, *, verify=True):
    if split not in ("old_train", "old_validation"):
        raise ValueError(f"Not a Stage-1 allowed split: {split}")
    folder = Path(stage1_root) / "data" / ("train" if split == "old_train" else "validation")
    files = sorted(folder.glob("*.json"))
    rows = []
    for path in files:
        record = read_json(path)
        rows.append(_stage1_row(record, split, root, verify=verify))
    if len(rows) != EXPECTED_ROWS[split]:
        raise ValueError(f"{split} row count {len(rows)} != {EXPECTED_ROWS[split]}")
    return rows


def load_new_split(manifest, split, root, *, verify=True):
    if split not in ("new_train", "new_validation"):
        raise ValueError(f"Not a new allowed split: {split}")
    rows = _load_new_split(manifest, split, root, verify=verify)
    if len(rows) != EXPECTED_ROWS[split]:
        raise ValueError(f"{split} row count {len(rows)} != {EXPECTED_ROWS[split]}")
    return rows


def _split_keys(rows):
    return {
        "families": {row.family for row in rows},
        "pose_hashes": {row.numeric_pose_sha256 for row in rows},
        "pose_anchors": {row.pose_anchor for row in rows},
        "image_hashes": {stamp for row in rows for _, stamp in row.image_hashes},
        "anchors": {row.views.as_posix() for row in rows},
        "uids": {row.uid for row in rows},
    }


def validate_split_identity(train_rows, validation_rows):
    train, val = _split_keys(train_rows), _split_keys(validation_rows)
    overlap = {key: sorted(train[key] & val[key]) for key in train}
    if any(overlap.values()):
        raise ValueError(f"Train/validation identity overlap: {overlap}")
    return overlap


def load_evidence(evidence_root, split, rows):
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Evidence split not allowed: {split}")
    base = Path(evidence_root)
    candidates = [base / f"{split}.pt", base / "evidence" / f"{split}.pt"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Evidence cache not found for {split} under {base}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    evidence = payload.get("evidence")
    receipts = payload.get("receipts", {})
    if not isinstance(evidence, dict):
        raise ValueError(f"Invalid evidence payload: {path}")
    uids = [row.uid for row in rows]
    if set(evidence) != set(uids):
        missing = sorted(set(uids) - set(evidence))
        extra = sorted(set(evidence) - set(uids))
        raise ValueError(f"Evidence UID coverage mismatch for {split}: missing={len(missing)} extra={len(extra)}")
    samples = receipts.get("samples", ()) if isinstance(receipts, dict) else ()
    if samples and {item["uid"] for item in samples} != set(uids):
        raise ValueError(f"Evidence receipts UID coverage mismatch for {split}")
    for uid, values in evidence.items():
        if not isinstance(values, dict) or not set(values) <= set(EVIDENCE_KEYS):
            raise ValueError(f"Invalid evidence tensor keys for {split}/{uid}")
        if not all(key in values for key in ("foot_xyz_m", "foot_valid", "hand_xyz_m", "hand_valid",
                                             "palm_normal", "palm_normal_valid", "pelvis_z_m", "pelvis_valid")):
            raise ValueError(f"Evidence missing required fields for {split}/{uid}")
        for key in ("foot_valid", "hand_valid", "palm_normal_valid", "pelvis_valid"):
            if values[key].dtype != torch.bool:
                raise ValueError(f"Evidence validity mask must be bool for {split}/{uid}/{key}")
    return evidence, {"path": str(path), "sha256": file_sha(path), "bytes": path.stat().st_size,
                      "sample_count": len(evidence)}


def load_datasets(*, stage1_root, manifest, data_root, evidence_root, verify=True):
    root = Path(data_root).resolve()
    stage1_root = Path(stage1_root).resolve()
    manifest = Path(manifest).resolve()
    evidence_root = Path(evidence_root).resolve()
    if not stage1_root.is_dir():
        raise FileNotFoundError(stage1_root)
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    datasets = {}
    datasets["old_train"] = load_stage1_split(stage1_root, "old_train", root, verify=verify)
    datasets["old_validation"] = load_stage1_split(stage1_root, "old_validation", root, verify=verify)
    datasets["new_train"] = load_new_split(manifest, "new_train", root, verify=verify)
    datasets["new_validation"] = load_new_split(manifest, "new_validation", root, verify=verify)
    train = datasets["old_train"] + datasets["new_train"]
    validation = datasets["old_validation"] + datasets["new_validation"]
    overlap = validate_split_identity(train, validation)
    evidence, evidence_meta = {}, {}
    for split in ALLOWED_SPLITS:
        evidence[split], evidence_meta[split] = load_evidence(evidence_root, split, datasets[split])
    identity = {
        "stage1_root": str(stage1_root),
        "manifest": {"path": str(manifest), "sha256": file_sha(manifest)},
        "data_root": str(root),
        "evidence_root": str(evidence_root),
        "rows": {split: len(rows) for split, rows in datasets.items()},
        "split_overlap": overlap,
        "evidence": evidence_meta,
        "split_receipts": {split: hashlib_rows(rows) for split, rows in datasets.items()},
    }
    return datasets, evidence, identity


def hashlib_rows(rows):
    records = [{"uid": row.uid, "id": row.id, "pose_sha256": row.numeric_pose_sha256,
                "views": row.views.as_posix(), "pose": row.pose.as_posix(),
                "furniture": row.furniture.as_posix()} for row in rows]
    return sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def dataset_stats(rows):
    values = list(rows)
    by_pose = defaultdict(list)
    for row in values:
        by_pose[row.numeric_pose_sha256].append(row)
    state = Counter()
    lift = Counter()
    rail = Counter()
    thigh = Counter()
    rail_known = Counter()
    thigh_known = Counter()
    banks = Counter()
    furniture = set()
    for row in values:
        state[row.hand_state] += 1
        lift[row.lift_side] += 1
        rail[row.rail_contact] += 1
        thigh[row.thigh_contact] += 1
        rail_known[row.rail_known] += 1
        thigh_known[row.thigh_known] += 1
        banks[row.bank] += 1
        furniture.add(row.furniture.as_posix())
    same_pose_groups = [members for members in by_pose.values() if len(members) > 1]
    same_pose_multi_appearance = [members for members in same_pose_groups
                                  if len({member.appearance for member in members}) > 1]
    return {
        "rows": len(values),
        "unique_ids": len({row.id for row in values}),
        "unique_numeric_poses": len(by_pose),
        "unique_pose_anchors": len({row.pose_anchor for row in values}),
        "families": len({row.family for row in values}),
        "furniture_assets": len(furniture),
        "banks": dict(sorted(banks.items())),
        "actions": dict(sorted(Counter(row.action for row in values).items())),
        "appearances": dict(sorted(Counter(row.appearance for row in values).items())),
        "hand_states": dict(sorted(Counter(row.hand_state for row in values).items(),
                                   key=lambda item: (item[0] is None, str(item[0])))),
        "lift_sides": dict(sorted(lift.items(), key=lambda item: str(item[0]))),
        "rail_contact_distribution": dict(sorted((str(key), count) for key, count in rail.items())),
        "thigh_contact_distribution": dict(sorted((str(key), count) for key, count in thigh.items())),
        "rail_known_distribution": dict(sorted((str(key), count) for key, count in rail_known.items())),
        "thigh_known_distribution": dict(sorted((str(key), count) for key, count in thigh_known.items())),
        "same_pose_groups": len(same_pose_groups),
        "same_pose_extra_rows": sum(len(group) - 1 for group in same_pose_groups),
        "same_pose_multi_appearance_groups": len(same_pose_multi_appearance),
        "same_pose_multi_view_groups": len(same_pose_groups),
        "rows_with_multi_view": len(values) * 3,
        "unique_view_paths": len({row.views.as_posix() for row in values}),
        "cameras_per_row": 3,
        "row_identity": {"numeric_pose_sha256": True, "reference_pose": True},
    }


def sampling_identity(datasets):
    return {
        "old_train_rows": len(datasets["old_train"]),
        "new_train_rows": len(datasets["new_train"]),
        "old_validation_rows": len(datasets["old_validation"]),
        "new_validation_rows": len(datasets["new_validation"]),
        "total_train_rows": len(datasets["old_train"]) + len(datasets["new_train"]),
        "total_dev_rows": len(datasets["old_validation"]) + len(datasets["new_validation"]),
        "train_validation_overlap": validate_split_identity(
            datasets["old_train"] + datasets["new_train"],
            datasets["old_validation"] + datasets["new_validation"]),
    }


def evidence_coverage(evidence, rows):
    counts = {key: 0 for key in ("foot_valid", "hand_valid", "palm_normal_valid", "pelvis_valid")}
    totals = {"foot_valid": 4, "hand_valid": 8, "palm_normal_valid": 2, "pelvis_valid": 1}
    for row in rows:
        values = evidence[row.uid]
        for key in counts:
            counts[key] += int(values[key].sum())
    return {key: {"valid": counts[key], "total": totals[key] * len(rows),
                  "rate": counts[key] / max(totals[key] * len(rows), 1)} for key in counts}


def difference_pairs(cases):
    pairs = []
    for (i, first), (j, second) in combinations(enumerate(cases), 2):
        if (first["family"], first["appearance"]) != (second["family"], second["appearance"]):
            continue
        if first.get("hand_state") != second.get("hand_state") and first.get("lift_side") == second.get("lift_side"):
            pairs.append((i, j, "hand"))
        if first.get("lift_side") != second.get("lift_side") and first.get("hand_state") == second.get("hand_state"):
            pairs.append((i, j, "foot"))
    return pairs


def choose_indices(cases, count, rng, *, pair=False, pairs=None):
    if not pair:
        return rng.choices(range(len(cases)), k=count), []
    options = difference_pairs(cases) if pairs is None else pairs
    by_kind = {kind: [item for item in options if item[-1] == kind] for kind in ("hand", "foot")}
    if any(not choices for choices in by_kind.values()):
        raise ValueError("Each new training CAD must offer hand and foot pairs")
    indices, pair_positions = [], []
    varied = [index for index, case in enumerate(cases) if case["appearance"] == "varied"]
    varied_slots = min(2, len(varied), max(0, count - 4))
    for pair_number in range((count - varied_slots) // 2):
        kind = ("hand", "foot")[pair_number % 2]
        first, second, _ = rng.choice(by_kind[kind])
        pair_positions.append((len(indices), len(indices) + 1, kind))
        indices.extend((first, second))
    indices.extend(rng.sample(varied, k=varied_slots))
    indices.extend(rng.choices(range(len(cases)), k=count - len(indices)))
    return indices, pair_positions


def _limb_visibility():
    capsules = (
        (0, 12, 0.110, (1, 2, 16, 17)),
        (16, 17, 0.062, (0,)),
        (16, 18, 0.036, ()),
        (17, 19, 0.036, ()),
        (18, 20, 0.028, ()),
        (19, 21, 0.028, ()),
        (1, 4, 0.060, (0,)),
        (2, 5, 0.060, (0,)),
        (4, 7, 0.039, ()),
        (5, 8, 0.039, ()),
        (7, 10, 0.028, ()),
        (8, 11, 0.028, ()),
    )
    return capsules


_LIMB_CAPSULES = _limb_visibility()


def _box_occlusion(origins, rays, bounds):
    if not bounds:
        return torch.zeros_like(rays[..., 0], dtype=torch.bool)
    minimum, maximum = torch.as_tensor(bounds, device=rays.device, dtype=rays.dtype).unbind(1)
    origins = origins.unsqueeze(-2)
    rays = rays.unsqueeze(-2)
    parallel = rays.abs() < 1e-8
    safe_rays = torch.where(parallel, 1.0, rays)
    t1 = (minimum - origins) / safe_rays
    t2 = (maximum - origins) / safe_rays
    enter = torch.where(parallel, -torch.inf, torch.minimum(t1, t2)).amax(-1)
    leave = torch.where(parallel, torch.inf, torch.maximum(t1, t2)).amin(-1)
    parallel_miss = (parallel & ((origins < minimum) | (origins > maximum))).any(-1)
    overlaps = (~parallel_miss) & (enter <= leave) & (leave >= 0.0) & (enter < 1.0 - 1e-5)
    return overlaps.any(-1)


def _segment_distance_squared(offset, ray, segment):
    def dot(a, b):
        return (a * b).sum(-1)

    ray_square = dot(ray, ray)
    segment_square = dot(segment, segment)
    mixed = dot(ray, segment)
    offset_ray = dot(offset, ray)
    offset_segment = dot(offset, segment)
    denominator = ray_square * segment_square - mixed.square()

    def distance(t, u):
        difference = offset + t[..., None] * ray - u[..., None] * segment
        return difference.square().sum(-1)

    t = (mixed * offset_segment - segment_square * offset_ray) / denominator.clamp_min(1e-12)
    u = (ray_square * offset_segment - mixed * offset_ray) / denominator.clamp_min(1e-12)
    interior = (denominator > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    nearest = torch.where(interior, distance(t.clamp(0, 1), u.clamp(0, 1)), torch.inf)
    ray_square = ray_square.clamp_min(1e-12)
    segment_square = segment_square.clamp_min(1e-12)
    zero = torch.zeros_like(nearest)
    one = torch.ones_like(nearest)
    nearest = torch.minimum(nearest, distance(zero, (offset_segment / segment_square).clamp(0, 1)))
    nearest = torch.minimum(nearest, distance(one, ((offset_segment + mixed) / segment_square).clamp(0, 1)))
    nearest = torch.minimum(nearest, distance((-offset_ray / ray_square).clamp(0, 1), zero))
    return torch.minimum(nearest, distance(((mixed - offset_ray) / ray_square).clamp(0, 1), one))


def _body_occlusion(joints, origins, rays):
    starts = [start for start, _, _, _ in _LIMB_CAPSULES]
    ends = [end for _, end, _, _ in _LIMB_CAPSULES]
    radii = rays.new_tensor([radius for _, _, radius, _ in _LIMB_CAPSULES])
    blocks_joint = torch.tensor(
        [[joint not in (start, end, *related) for start, end, _, related in _LIMB_CAPSULES]
         for joint in EVAL_JOINTS], device=rays.device, dtype=torch.bool)
    first = joints[:, None, None, starts]
    segment = joints[:, None, None, ends] - first
    offsets = origins.unsqueeze(-2) - first
    length = torch.linalg.vector_norm(rays, dim=-1, keepdim=True)
    shortened_rays = rays * (1.0 - 0.03 / length.clamp_min(0.03))
    distance = _segment_distance_squared(offsets, shortened_rays.unsqueeze(-2), segment)
    return ((distance < radii.square()) & blocks_joint).any(-1)


@torch.no_grad()
def joint_visibility(joints, cameras, chair):
    if joints.ndim != 3 or joints.shape[1:] != (55, 3):
        raise ValueError("Expected B×55×3 SMPL-X joints")
    if cameras.ndim != 3 or cameras.shape[0] != joints.shape[0] or cameras.shape[-1] != 16:
        raise ValueError("Expected matching B×V×16 camera parameters")
    rotation = cameras[..., :9].reshape(*cameras.shape[:2], 3, 3)
    translation = cameras[..., 9:12]
    selected = joints[:, EVAL_JOINTS]
    local = selected[:, None] @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)
    depth = local[..., 2:3]
    pixels = (local[..., :2] / depth.clamp_min(1e-8) * cameras[..., None, 12:14]
              + cameras[..., None, 14:16])
    visible = (depth.squeeze(-1) > 1e-6) & ((pixels >= 0) & (pixels < 1)).all(-1)
    origin = -torch.einsum("bvji,bvj->bvi", rotation, translation).unsqueeze(-2)
    rays = selected[:, None] - origin
    boxes = [(box["min"], box["max"]) for box in chair["collision_boxes"]]
    return visible & ~_box_occlusion(origin, rays, boxes) & ~_body_occlusion(joints, origin, rays)


class RegressionResources:
    """Frozen real preparation cache mirroring historical UpperResources."""

    def __init__(self, datasets, evidence, *, body_path=None, palm_regions_path=None, splits=ALLOWED_SPLITS):
        self.datasets = datasets
        self.evidence = evidence
        self.body = BodyModel(Path(body_path) if body_path else asset_path("smplx_neutral"))
        self.regions = read_json(palm_regions_path or asset_path("unified.palm_regions"))
        self.assets = {}
        for split in splits:
            for sample in datasets[split]:
                if sample.furniture not in self.assets:
                    self.assets[sample.furniture] = read_json(sample.furniture)
        self.contact = UpperSurfaceContact(self.body, self.regions)
        palm_vertices = torch.tensor(
            [index for side in SIDES for part in ("heel", "radial", "ulnar") for index in self.regions[side][part]],
            dtype=torch.long)
        self.palm_ids = {}
        self.meshes = {}
        for path, asset in self.assets.items():
            mesh = MeshTraining(self.body, asset, representative_count=144,
                                extra_indices=self.contact.extra_indices.tolist())
            self.meshes[path] = mesh
            ids = torch.searchsorted(mesh.vertex_indices, palm_vertices)
            if not torch.equal(mesh.vertex_indices[ids], palm_vertices):
                raise ValueError(f"Surface span must cover original palm vertex IDs: {path}")
            self.palm_ids[path] = ids
        self.items = {}
        self._prepare(splits)

    def _prepare(self, splits):
        for split in splits:
            if split in self.items:
                continue
            prepared = []
            for sample in self.datasets[split]:
                asset = self.assets[sample.furniture]
                triplet = read_triplet(sample.views, sample.furniture, sample.camera_ids)
                images, camera = load_inputs(triplet, IMAGE_SIZE)
                if tuple(images.shape) != (3, 3, 120, 160) or images.dtype != torch.uint8:
                    raise ValueError(f"Invalid RGB triplet for {sample.uid}")
                if tuple(camera.shape) != (3, 16) or camera.dtype != torch.float32:
                    raise ValueError(f"Invalid camera features for {sample.uid}")
                pose_np, translation_np = load_pose_npz(sample.pose)
                pose = torch.from_numpy(pose_np)
                translation = torch.from_numpy(translation_np)
                joints = reconstruct_joints(self.body, pose[None], translation[None])
                pixels, _ = project_joints(joints[:, EVAL_JOINTS], camera[None])
                visible = joint_visibility(joints, camera[None], asset)[0]
                mesh = self.meshes[sample.furniture]
                surface = mesh.vertices(pose[None], translation[None])[0]
                prepared.append(dict(
                    row=sample, images=images, camera=camera, pose=pose, translation=translation,
                    joints=joints[0], pixels=pixels[0], visible=visible, surface=surface,
                    mesh=mesh, evidence=self.evidence[split][sample.uid],
                    rail_known=torch.tensor(sample.rail_known, dtype=torch.bool),
                    thigh_known=torch.tensor(sample.thigh_known, dtype=torch.bool),
                ))
            self.items[split] = prepared
            print("PREPARED", split, len(prepared), flush=True)


def evidence_batch(items):
    first = items[0]["evidence"]
    return {name: torch.stack([item["evidence"][name] for item in items]) for name in first}


def batch_items(items, selections=None):
    selections = [CAMERAS] * len(items) if selections is None else selections
    images, cameras, pixels, masks = (
        torch.stack([row[key][view] for row, view in zip(items, selections, strict=True)])
        for key in ("images", "camera", "pixels", "visible"))
    return (images.float() / 127.5 - 1.0, cameras, pixels, masks,
            *(torch.stack([row[key] for row in items]) for key in ("pose", "translation", "joints", "surface")),
            torch.tensor([row["row"].rail_contact for row in items], dtype=torch.bool),
            torch.tensor([row["row"].thigh_contact for row in items], dtype=torch.bool), None)


def prepare_batch(resources, key, items, pairs, generator, noise_generator):
    packed = batch_items(items)
    known = torch.tensor([item["row"].rail_known for item in items], dtype=torch.bool)
    return (packed, resources.assets[key], resources.meshes[key], resources.palm_ids[key], generator,
            dict(evidence=evidence_batch(items), rail_known=known, pair_indices=pairs))


class RegressionSampler:
    def __init__(self, resources):
        self.resources = resources
        self.old = self.groups(resources.items["old_train"])
        self.new = self.groups(resources.items["new_train"])
        self.cases = {path: [dict(family=item["row"].family, appearance=item["row"].appearance,
                                 hand_state=item["row"].hand_state, lift_side=item["row"].lift_side)
                             for item in rows] for path, rows in self.new.items()}
        self.options = {path: difference_pairs(cases) for path, cases in self.cases.items()}
        self.buckets = defaultdict(list)
        for path, items in self.old.items():
            kind = category(resources.assets[path], items[0]["row"])
            self.buckets[kind].extend([path] * len(items))
        self.old_kinds = sorted(self.buckets)
        self.new_keys = sorted(self.new)

    @staticmethod
    def groups(items):
        by_asset = defaultdict(list)
        for item in items:
            by_asset[item["row"].furniture].append(item)
        return by_asset

    def state_summary(self):
        return {
            "old_kinds": list(self.old_kinds),
            "new_keys": [str(path) for path in self.new_keys],
            "old_bucket_counts": {key: len(value) for key, value in self.buckets.items()},
            "old_asset_rows": {str(path): len(items) for path, items in self.old.items()},
            "new_asset_rows": {str(path): len(items) for path, items in self.new.items()},
            "pair_option_counts": {str(path): {"hand": sum(1 for item in options if item[-1] == "hand"),
                                               "foot": sum(1 for item in options if item[-1] == "foot")}
                                   for path, options in self.options.items()},
        }

    def sample(self, step, rng):
        if step % 3 == 0:
            key = rng.choice(self.new_keys)
            indices, pairs = choose_indices(self.cases[key], 8, rng, pair=True, pairs=self.options[key])
            return key, [self.new[key][i] for i in indices], [(a, b) for a, b, _ in pairs], "new"
        legacy_step = step - step // 3 - 1
        kind = self.old_kinds[legacy_step % len(self.old_kinds)]
        key = rng.choice(self.buckets[kind])
        items = self.old[key]
        return key, rng.choices(items, k=8), [], "old"
