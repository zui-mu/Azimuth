"""Real Course-6 Target Decoder dataset from the sealed Unified contract captures.

Only the sealed train/development manifest rows are exposed through this loader.
Reference poses/meshes are used as training supervision; solver inference never
reads them.  The frozen regress900/gate models and the historical local evidence
cache provide the model inputs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from azimuth.core.assets import asset_path, configure_asset_root
from azimuth.prediction.unified._core.body import MODEL_TO_CHAIR, axis_angle_to_matrix
from azimuth.prediction.unified._core.contact_data import read_triplet, load_inputs, read
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.geometry_pilot import parameters
from azimuth.prediction.unified._core.mesh_training import MeshTraining
from azimuth.prediction.unified._core.mirror_frame import SagittalFrame, sagittal_basis

SIDES = ("left", "right")
STATES = {"rail": 0, "thigh": 1, "free": 2}
POSE_SLICES = {
    "global_orient": slice(0, 1),
    "body_pose": slice(1, 22),
    "jaw_pose": slice(22, 23),
    "leye_pose": slice(23, 24),
    "reye_pose": slice(24, 25),
    "left_hand_pose": slice(25, 40),
    "right_hand_pose": slice(40, 55),
}


ENV_DATA_ROOT = "AZIMUTH_COURSE_DATA_ROOT"
ENV_TRAIN_MANIFEST = "AZIMUTH_COURSE_TRAIN_MANIFEST"
ENV_TRAIN_EVIDENCE = "AZIMUTH_COURSE_TRAIN_EVIDENCE"
ENV_VALIDATION_EVIDENCE = "AZIMUTH_COURSE_VALIDATION_EVIDENCE"


def project_root(start=None):
    path = Path(start or __file__).resolve()
    for parent in (path, *path.parents):
        if (parent / "outputs/training/agent_runs").is_dir():
            return parent
    raise FileNotFoundError(
        "Could not locate the Azimuth project root containing outputs/training/agent_runs; "
        "provide explicit data_root/manifest paths or AZIMUTH_COURSE_DATA_ROOT / "
        "AZIMUTH_COURSE_TRAIN_MANIFEST")


def _explicit_path(value, env_names=()):
    if value is not None and str(value).strip():
        return Path(value).expanduser().resolve()
    for env_name in env_names:
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip():
            return Path(raw).expanduser().resolve()
    return None


def _discover_manifest(root):
    direct = Path(root) / "data/manifest.json"
    if direct.is_file():
        return direct
    candidates = sorted((Path(root) / "outputs/training/agent_runs").glob("*/data/manifest.json"))
    if not candidates:
        raise FileNotFoundError(
            "Training manifest not found; provide --manifest/--data-root or set "
            f"{ENV_TRAIN_MANIFEST}/{ENV_DATA_ROOT}")
    if len(candidates) > 1:
        raise ValueError(
            "Multiple training manifests found; provide an explicit manifest path: "
            + ", ".join(str(path) for path in candidates))
    return candidates[0]


def default_data_paths(*, data_root=None, manifest_path=None,
                       evidence_train_path=None, evidence_validation_path=None):
    explicit_root = _explicit_path(data_root, (ENV_DATA_ROOT,))
    root = explicit_root if explicit_root is not None else project_root()
    manifest = _explicit_path(manifest_path, (ENV_TRAIN_MANIFEST,))
    if manifest is None:
        manifest = _discover_manifest(root)
    if not manifest.is_file():
        raise FileNotFoundError(f"Training manifest is missing: {manifest}")
    run_dir = manifest.parent.parent if manifest.parent.name == "data" else manifest.parent
    evidence_train = _explicit_path(evidence_train_path, (ENV_TRAIN_EVIDENCE,))
    evidence_validation = _explicit_path(evidence_validation_path, (ENV_VALIDATION_EVIDENCE,))
    return {
        "root": root,
        "run": run_dir,
        "manifest": manifest,
        "evidence_train": evidence_train or (run_dir / "evidence/new_train.pt"),
        "evidence_validation": evidence_validation or (run_dir / "evidence/new_validation.pt"),
    }


@dataclass(frozen=True)
class TrainingRow:
    id: str
    case: str
    family: str
    split: str
    furniture: str
    views: str
    pose: str
    mesh: str
    checks: str
    camera_ids: tuple
    image_sha256: tuple
    cameras_sha256: str
    registration_sha256: str
    pose_sha256: str
    hand_state: str
    hand_side: str
    lift_side: str | None
    action: str
    appearance: str
    rail_contact: tuple
    thigh_contact: tuple
    uid: str


def _sha(path):
    h = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _relative(root, path):
    return Path(path).resolve().relative_to(root.resolve()).as_posix()


def load_reference_pose(path):
    with np.load(path, allow_pickle=False) as archive:
        if np.any(archive["betas"]) or np.any(archive["expression"]):
            raise ValueError("Expected fixed neutral SMPL-X shape/expression in reference pose")
        if archive["use_pca"].item() or not archive["flat_hand_mean"].item():
            raise ValueError("Expected literal hand axis-angles in reference pose")
        if not np.array_equal(archive["model_to_chair"], MODEL_TO_CHAIR):
            raise ValueError("Unexpected model-to-chair axis conversion in reference pose")
        pose = np.empty((55, 3), dtype=np.float32)
        for name, indices in POSE_SLICES.items():
            pose[indices] = archive[name].reshape(pose[indices].shape)
        transl = np.asarray(archive["transl"], dtype=np.float32).reshape(3)
    if not (np.isfinite(pose).all() and np.isfinite(transl).all()):
        raise ValueError("Nonfinite reference pose or translation")
    return torch.from_numpy(pose), torch.from_numpy(transl)


def _pose_signature(path):
    pose, translation = load_reference_pose(path)
    return sha256(pose.numpy().tobytes() + translation.numpy().tobytes()).hexdigest()


def load_manifest_rows(split, *, manifest_path=None, data_root=None, verify_hashes=True):
    paths = default_data_paths(data_root=data_root, manifest_path=manifest_path)
    manifest_path = paths["manifest"]
    root = paths["root"]
    data = read(manifest_path)
    rows_raw = data["rows"] if isinstance(data, dict) else data
    selected = [row for row in rows_raw if row.get("split") == split]
    expected = {"train": (96, 72, 8, {"rail": 32, "thigh": 32, "hover": 32}),
                "validation": (48, 36, 4, {"rail": 16, "thigh": 16, "hover": 16})}
    if split not in expected:
        raise ValueError("Course-6 training only exposes train/validation manifest splits")
    n, poses, families, state_counts = expected[split]
    if len(selected) != n:
        raise ValueError(f"{split} row count {len(selected)} != {n}")
    if len({row["pose_sha256"] for row in selected}) != poses:
        raise ValueError(f"{split} unique pose count mismatch")
    if len({row["family"] for row in selected}) != families:
        raise ValueError(f"{split} family count mismatch")
    counts = Counter(row.get("hand_state") for row in selected)
    if dict(counts) != state_counts:
        raise ValueError(f"{split} hand_state distribution mismatch: {counts}")
    rows = []
    for raw in selected:
        views = root / raw["views"]
        furniture = root / raw["furniture"]
        pose = root / raw["pose"]
        mesh = root / raw["mesh"]
        checks = root / raw["checks"]
        for path in (views, furniture, pose, mesh, checks):
            if not path.exists():
                raise FileNotFoundError(path)
        if verify_hashes:
            cameras = views / "cameras.json"
            registration = views / "registration.json"
            if _sha(cameras) != raw["cameras_sha256"]:
                raise ValueError(f"Camera hash mismatch: {raw['id']}")
            if _sha(registration) != raw["registration_sha256"]:
                raise ValueError(f"Registration hash mismatch: {raw['id']}")
            for rel, digest in raw.get("image_sha256", {}).items():
                if _sha(views / rel) != digest:
                    raise ValueError(f"Image hash mismatch {raw['id']}: {rel}")
            if _pose_signature(pose) != raw["pose_sha256"]:
                raise ValueError(f"Reference pose signature mismatch: {raw['id']}")
        view_rel = raw["views"]
        uid = f"{raw['id']}::{view_rel}"
        rows.append(TrainingRow(
            id=raw["id"], case=raw.get("case", raw["id"]), family=raw["family"],
            split=split, furniture=raw["furniture"], views=raw["views"],
            pose=raw["pose"], mesh=raw["mesh"], checks=raw["checks"],
            camera_ids=tuple(raw.get("camera_ids", ())), image_sha256=tuple(
                sorted(raw.get("image_sha256", {}).items())),
            cameras_sha256=raw["cameras_sha256"], registration_sha256=raw["registration_sha256"],
            pose_sha256=raw["pose_sha256"], hand_state=raw["hand_state"],
            hand_side=raw.get("hand_side", ""), lift_side=raw.get("lift_side"),
            action=raw.get("action", ""), appearance=raw.get("appearance", ""),
            rail_contact=tuple(raw["rail_contact"]), thigh_contact=tuple(raw["thigh_contact"]),
            uid=uid))
    return rows


def verify_split_separation(rows_train, rows_dev):
    def keys(rows):
        return {
            "family": {row.family for row in rows},
            "pose": {row.pose_sha256 for row in rows},
            "views": {row.views for row in rows},
            "family_prefix": {row.family.rsplit("_", 2)[0] for row in rows},
        }
    train, dev = keys(rows_train), keys(rows_dev)
    overlap = {name: len(train[name] & dev[name]) for name in train}
    if any(overlap.values()):
        raise ValueError(f"Train/development overlap detected: {overlap}")
    return overlap


def load_evidence_cache(split, *, path=None, manifest_path=None, data_root=None):
    paths = default_data_paths(manifest_path=manifest_path, data_root=data_root)
    path = Path(path or (paths["evidence_train"] if split == "train" else paths["evidence_validation"]))
    payload = torch.load(path, weights_only=False, map_location="cpu")
    evidence = payload["evidence"]
    receipts = payload["receipts"]
    if len(evidence) != len(receipts["samples"]):
        raise ValueError("Evidence cache sample count differs from receipts")
    return evidence, {
        "path": str(path), "sha256": _sha(path),
        "sample_count": len(evidence),
        "uid_count": len({item["uid"] for item in receipts["samples"]}),
    }


def _state_from_labels(row):
    return torch.tensor([
        0 if row.rail_contact[0] else 1 if row.thigh_contact[0] else 2,
        0 if row.rail_contact[1] else 1 if row.thigh_contact[1] else 2,
    ], dtype=torch.long)


def _stage2_and_gate(model, images, cameras, asset, evidence):
    boxes, mask, supports = contact_geometry_inputs(asset, 1, "cpu")
    with torch.inference_mode():
        raw, diagnostic = model.regress(
            images[None].float() / 127.5 - 1.0, cameras[None], boxes, mask, supports,
            evidence={key: value[None] for key, value in evidence.items()})
        q, t = parameters(raw, model.regress.checkpoint_stats())
        shot = diagnostic["upper"]
        seed_q, seed_t = shot["seed_pose"][0], shot["translation"][0]
        vertices, joints = model.body(seed_q, seed_t)
        rotation = model.body.model_to_chair @ axis_angle_to_matrix(seed_q[0])
        frame = SagittalFrame(sagittal_basis(
            rotation[None], hip_right_minus_left=(joints[2] - joints[1])[None]))
        gate = model.gate.predict(evidence, vertices, asset, frame, joints[0])
        route = [STATES[gate["sides"][side]["state"]] for side in SIDES]
    return q[0].detach().clone(), t[0].detach().clone(), torch.tensor(route, dtype=torch.long), gate, supports[0, 6:].reshape(2, 6).detach().clone()


@torch.inference_mode()
def prepare_entries(model, decoder, rows, evidence_cache, assets, meshes, *,
                    split, verify_inputs=True, data_root=None):
    """Prepare model inputs and reference supervision for one split.

    `state` is the sealed true training label; `state_gate` is the frozen gate
    prediction and is the deployment condition used for development evaluation.
    The reference pose/translation/surface are stored only for training losses
    and offline evaluation.
    """
    root = Path(data_root).resolve() if data_root is not None else project_root()
    entries = []
    for row in rows:
        evidence = evidence_cache.get(row.uid)
        if evidence is None:
            raise KeyError(f"Missing historical calibrated evidence for {row.uid}")
        asset = assets[row.furniture]
        mesh = meshes[row.furniture]
        views = root / row.views
        furniture = root / row.furniture
        triplet = read_triplet(views, furniture, camera_ids=row.camera_ids or None)
        images, cameras = load_inputs(triplet)
        q, t, state_gate, gate_answer, rails = _stage2_and_gate(model, images, cameras, asset, evidence)
        measured = torch.nan_to_num(evidence["hand_xyz_m"]).detach().clone()
        quality = (evidence["hand_confidence"] * evidence["hand_valid"]).detach().clone()
        normal = torch.nan_to_num(evidence["palm_normal"]).detach().clone()
        normal_quality = (evidence["palm_normal_confidence"] * evidence["palm_normal_valid"]).detach().clone()
        joints, _ = decoder.frames(q[None], t[None])
        anchor = joints[0, [20, 21]].lerp(measured[:, 0], 0.65 * quality[:, 0, None])
        thigh = decoder.thigh_cue(q[None], t[None], mesh, anchor[None, :, :2])[0].detach().clone()
        ref_pose, ref_t = load_reference_pose(root / row.pose)
        surface = mesh.vertices(ref_pose[None], ref_t[None])[0].detach().clone()
        with np.load(root / row.mesh, allow_pickle=False) as archive:
            ref_joints = torch.as_tensor(archive["joints_m"], dtype=torch.float32).detach().clone()
        item = {
            "row": row, "surface": surface, "pose": ref_pose, "translation": ref_t,
            "reference_joints": ref_joints,
        }
        entries.append({
            "item": item, "pose": q, "translation": t, "rails": rails,
            "state": _state_from_labels(row), "state_gate": state_gate,
            "measured": measured, "quality": quality, "normal": normal,
            "normal_quality": normal_quality, "thigh": thigh,
        })
    return entries


def serialize_entries(entries):
    return [{
        "row": asdict(entry["item"]["row"]),
        "item": {key: entry["item"][key] for key in ("surface", "pose", "translation", "reference_joints")},
        **{key: entry[key] for key in ("pose", "translation", "rails", "state", "state_gate",
                                       "measured", "quality", "normal", "normal_quality", "thigh")},
    } for entry in entries]


def deserialize_entries(payload):
    entries = []
    for record in payload:
        raw_row = dict(record["row"])
        raw_row["camera_ids"] = tuple(raw_row["camera_ids"])
        raw_row["image_sha256"] = tuple(tuple(item) for item in raw_row["image_sha256"])
        raw_row["rail_contact"] = tuple(raw_row["rail_contact"])
        raw_row["thigh_contact"] = tuple(raw_row["thigh_contact"])
        row = TrainingRow(**raw_row)
        item = {"row": row, **record["item"]}
        entries.append({"item": item, **{key: record[key] for key in (
            "pose", "translation", "rails", "state", "state_gate", "measured", "quality",
            "normal", "normal_quality", "thigh")}})
    return entries


def save_dataset_cache(path, train_entries, dev_entries, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "course6_target_decoder_dataset_v1",
        "metadata": metadata,
        "train": serialize_entries(train_entries),
        "validation": serialize_entries(dev_entries),
    }
    pending = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, pending)
    pending.replace(path)
    return {"path": str(path), "sha256": _sha(path), "bytes": path.stat().st_size}


def load_dataset_cache(path):
    payload = torch.load(path, weights_only=False, map_location="cpu")
    if payload.get("schema") != "course6_target_decoder_dataset_v1":
        raise ValueError("Unexpected Course-6 dataset cache schema")
    return deserialize_entries(payload["train"]), deserialize_entries(payload["validation"]), payload["metadata"]
