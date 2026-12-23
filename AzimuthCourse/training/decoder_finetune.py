"""Course-6 real ForwardRailTargets.mapping fine-tuning and development evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from training.training_budget import attempt, preflight
import torch
import torch.nn.functional as F

from azimuth.core.assets import asset_path, configure_asset_root
from azimuth.core.collision import assess_mesh
from azimuth.prediction.unified.runtime import UnifiedV1, EXPECTED_MAPPING_PARAMETERS, _file_sha256
from azimuth.prediction.unified._core.body import axis_angle_to_matrix
from azimuth.prediction.unified._core.contact_data import read
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.forward_rail import ForwardRailTargets, configure_rail_mesh
from azimuth.prediction.unified._core.mesh_training import MeshTraining
from azimuth.prediction.unified._core.rail_box import RailBoxSDF
from azimuth.prediction.unified._core.upper_surface import UpperSurfaceContact
from azimuth.solver.refiner.upper_refiner import Geometry as HandGeometry
from training.checkpoints import load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.datasets.target_decoder_dataset import (
    SIDES, TrainingRow, default_data_paths, load_dataset_cache, load_evidence_cache,
    load_manifest_rows, prepare_entries, project_root, save_dataset_cache,
    verify_split_separation,
)
from training.losses.arm_torso_clearance import ArmTorsoClearance
from training.losses.pose_regression_loss import TrainingUpperSurfaceContact
from training.losses.target_decoder_loss import LOSS, input_batch, training_loss

COURSE_ROOT = Path(__file__).resolve().parents[1]
FINETUNE_CONFIG = COURSE_ROOT / "configs/training/decoder_finetune_course6.yaml"
BASE_CONFIG = COURSE_ROOT / "configs/training/target_decoder.yaml"
MAPPING_KEYS = (
    "mapping.0.weight", "mapping.0.bias", "mapping.1.weight", "mapping.1.bias",
    "mapping.4.weight", "mapping.4.bias", "mapping.6.weight", "mapping.6.bias",
)
FINETUNE_FIELDS = (
    "schema", "status", "model_class", "trainable_component", "base_checkpoint",
    "base_checkpoint_sha256", "frozen_components", "seed", "optimizer", "learning_rate",
    "min_lr", "weight_decay", "gradient_clip", "scheduler", "scheduler_t_max",
    "batch_size", "steps", "short_steps", "checkpoint_steps", "noise_m",
    "arm_torso_weight_B", "arm_torso_weight_C", "arm_torso_hand_cap",
    "arm_torso_clearance_m", "arm_torso_scale_m", "arm_torso_topk",
    "arm_torso_adjacency_hops", "loss_weights",
)


def _mapping_digest(state):
    digest = sha256()
    for key in sorted(key for key in state if key.startswith("mapping.")):
        digest.update(key.encode("utf-8"))
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _state_digest(state):
    digest = sha256()
    for key in sorted(state):
        value = state[key]
        digest.update(key.encode("utf-8"))
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def read_finetune_config(path=None):
    path = Path(path or FINETUNE_CONFIG).resolve()
    config, info = load_training_config(path)
    validate_fields(config, consumed=FINETUNE_FIELDS, metadata=(), required=FINETUNE_FIELDS)
    if config["schema"] != "decoder_finetune_course6_v1" or config["model_class"] != "ForwardRailTargets":
        raise ValueError("Unexpected Course-6 decoder finetune config identity")
    if config["status"] != "COURSE6_RESEARCH" or config["trainable_component"] != "mapping":
        raise ValueError("Course-6 decoder finetune must train mapping only")
    if config["optimizer"] != "AdamW" or config["scheduler"] != "CosineAnnealingLR":
        raise ValueError("Unexpected Course-6 optimizer/scheduler")
    if set(config["loss_weights"]) != set(LOSS):
        raise ValueError("Course-6 loss_weights fields differ from historical target decoder loss")
    if any(not isinstance(value, (int, float)) or value < 0 for value in config["loss_weights"].values()):
        raise ValueError("Course-6 loss weights must be non-negative")
    if config["base_checkpoint"] != "decoder_30":
        raise ValueError("Course-6 base checkpoint must be decoder_30")
    if config["seed"] != 91423 or config["batch_size"] != 8 or config["steps"] != 60:
        raise ValueError("Course-6 protocol seed/batch/steps mismatch")
    if not isinstance(config["checkpoint_steps"], list) or config["checkpoint_steps"][0] != 0:
        raise ValueError("Course-6 checkpoint_steps must start with 0")
    if config["arm_torso_weight_B"] != 0.0 or abs(config["arm_torso_weight_C"] - 0.10) > 1e-12:
        raise ValueError("Course-6 arm_torso loss weights must be B=0 and C=0.10")
    if config["learning_rate"] <= 0 or config["min_lr"] <= 0 or config["gradient_clip"] <= 0:
        raise ValueError("Course-6 learning rate / clip invalid")
    return config, {"path": str(path), "sha256": info["sha256"], "bytes": info["bytes"]}


def source_identity():
    files = [
        "main.py",
        "configs/training/decoder_finetune_course6.yaml",
        "configs/training/target_decoder.yaml",
        "configs/unified_manifest.json",
        "training/train_decoder.py",
        "training/decoder_finetune.py",
        "training/checkpoints.py",
        "training/config.py",
        "training/datasets/target_decoder_dataset.py",
        "training/losses/target_decoder_loss.py",
        "training/losses/arm_torso_clearance.py",
        "src/azimuth/pipeline.py",
        "src/azimuth/prediction/unified/runtime.py",
        "src/azimuth/prediction/unified/_core/forward_rail.py",
        "src/azimuth/prediction/unified/_core/wrist_decoder.py",
        "src/azimuth/prediction/unified/_core/mirror_decoder.py",
        "src/azimuth/prediction/unified/_core/wrist_targets.py",
        "src/azimuth/prediction/unified/_core/geometry_pilot.py",
        "src/azimuth/prediction/unified/_core/upper_model.py",
        "src/azimuth/solver/refiner/geometry_refiner.py",
        "src/azimuth/solver/refiner/upper_refiner.py",
        "src/azimuth/solver/policy.py",
    ]
    return {f"AzimuthCourse/{rel}": _file_sha256(COURSE_ROOT / rel) for rel in files}


def _base_training_config():
    config, info = load_training_config(BASE_CONFIG)
    for key in ("training_clearance_margin_m", "second_palm_ceiling_mm", "loss_weights"):
        if key not in config:
            raise ValueError(f"Frozen target_decoder.yaml missing {key}")
    return config, info


def build_resources(model, rows, config, *, data_root=None):
    if not isinstance(model, UnifiedV1):
        raise TypeError("Course-6 decoder training requires the frozen UnifiedV1 backbone wrapper")
    root = Path(data_root).resolve() if data_root is not None else project_root()
    body, regions = model.body, model.regions
    assets = {}
    for row in rows:
        if row.furniture not in assets:
            assets[row.furniture] = read(root / row.furniture)
    contact_infer = UpperSurfaceContact(body, regions)
    contact_train = TrainingUpperSurfaceContact(body, regions)
    rail_box = RailBoxSDF(body, contact_infer)
    thigh_faces = {
        side: torch.as_tensor(model.gate.geometry.surfaces.thigh[side], dtype=torch.long)
        for side in SIDES
    }
    extra = torch.cat([
        contact_infer.extra_indices, rail_box.extra_indices,
        *[faces.flatten() for faces in thigh_faces.values()],
    ]).unique(sorted=True)
    if not torch.isin(contact_train.extra_indices, extra).all():
        raise ValueError("MeshTraining extra indices must include TrainingUpperSurfaceContact regions")
    meshes = {}
    for rel, asset in assets.items():
        mesh = MeshTraining(body, asset, representative_count=144, extra_indices=extra.tolist())
        configure_rail_mesh(mesh, asset)
        meshes[rel] = mesh
    indices = next(iter(meshes.values())).vertex_indices
    if any(not torch.equal(mesh.vertex_indices, indices) for mesh in meshes.values()):
        raise ValueError("Furniture-specific MeshTraining vertex indices differ")
    forward_config = model.config["decoder"]
    decoder = ForwardRailTargets(body, contact_infer, regions, **forward_config)
    for side, faces in thigh_faces.items():
        setattr(decoder, f"{side}_thigh", faces)
    saved, identity = load_checkpoint("decoder_30")
    if saved.get("step") != 30 or identity["sha256"] != config["base_checkpoint_sha256"]:
        raise ValueError("Frozen decoder_30 identity differs from Course-6 base config")
    decoder.load_state_dict(saved["decoder"], strict=True)
    parameter_names = sorted(name for name, _ in decoder.named_parameters())
    if tuple(parameter_names) != tuple(sorted(MAPPING_KEYS)):
        raise ValueError(f"Expected only mapping parameters on decoder, got {parameter_names}")
    count = int(sum(p.numel() for p in decoder.parameters()))
    if count != EXPECTED_MAPPING_PARAMETERS:
        raise ValueError(f"Trainable mapping parameter count {count} != {EXPECTED_MAPPING_PARAMETERS}")
    for name, parameter in decoder.named_parameters():
        parameter.requires_grad_(name.startswith("mapping."))
    base_frozen, base_info = _base_training_config()
    arm_supervisor = ArmTorsoClearance(
        body, contact_train,
        hand_cap=int(config["arm_torso_hand_cap"]),
        forearm_cap=None,
        clearance_m=float(config["arm_torso_clearance_m"]),
        scale_m=float(config["arm_torso_scale_m"]),
        topk=int(config["arm_torso_topk"]),
        adjacency_hops=int(config["arm_torso_adjacency_hops"]),
    )
    resources = SimpleNamespace(
        body=body, regions=regions, assets=assets, meshes=meshes,
        contact=contact_train, contact_infer=contact_infer, rail_box=rail_box,
        rail_margin=float(base_frozen["training_clearance_margin_m"]),
        palm_ceiling=float(base_frozen["second_palm_ceiling_mm"]) / 1000.0,
        forward_config=forward_config, decoder=decoder,
        arm_torso=arm_supervisor, base_identity=identity,
        base_config=base_frozen, base_config_info=base_info,
    )
    return resources


def _prepare_or_load_dataset(model, resources, config, cache_path, *, verify_hashes=True,
                             data_root=None, manifest_path=None,
                             evidence_train_path=None, evidence_validation_path=None):
    paths = default_data_paths(data_root=data_root, manifest_path=manifest_path,
                               evidence_train_path=evidence_train_path,
                               evidence_validation_path=evidence_validation_path)
    root = paths["root"]
    cache_path = Path(cache_path)
    rows_train = load_manifest_rows("train", manifest_path=paths["manifest"],
                                    data_root=root, verify_hashes=False)
    rows_dev = load_manifest_rows("validation", manifest_path=paths["manifest"],
                                  data_root=root, verify_hashes=False)
    overlap = verify_split_separation(rows_train, rows_dev)
    manifest_sha = _file_sha256(paths["manifest"])
    evidence_train, evidence_meta_train = load_evidence_cache(
        "train", path=paths["evidence_train"], manifest_path=paths["manifest"], data_root=root)
    evidence_dev, evidence_meta_dev = load_evidence_cache(
        "validation", path=paths["evidence_validation"], manifest_path=paths["manifest"], data_root=root)
    if cache_path.is_file():
        train_entries, dev_entries, meta = load_dataset_cache(cache_path)
        if meta.get("manifest_sha256") != manifest_sha:
            raise ValueError("Cached Course-6 dataset manifest identity differs")
        if meta.get("evidence_train", {}).get("sha256") != evidence_meta_train["sha256"] or \
                meta.get("evidence_validation", {}).get("sha256") != evidence_meta_dev["sha256"]:
            raise ValueError("Cached Course-6 dataset evidence identity differs")
        return train_entries, dev_entries, {
            "source": "cache", "path": str(cache_path), "sha256": _file_sha256(cache_path),
            "meta": meta, "overlap": overlap,
        }
    if verify_hashes:
        rows_train = load_manifest_rows("train", manifest_path=paths["manifest"],
                                        data_root=root, verify_hashes=True)
        rows_dev = load_manifest_rows("validation", manifest_path=paths["manifest"],
                                      data_root=root, verify_hashes=True)
    with torch.inference_mode():
        train_entries = prepare_entries(
            model, resources.decoder, rows_train, evidence_train, resources.assets, resources.meshes,
            split="train", verify_inputs=verify_hashes, data_root=root)
        dev_entries = prepare_entries(
            model, resources.decoder, rows_dev, evidence_dev, resources.assets, resources.meshes,
            split="validation", verify_inputs=verify_hashes, data_root=root)
    meta = {
        "manifest_sha256": manifest_sha,
        "evidence_train": evidence_meta_train,
        "evidence_validation": evidence_meta_dev,
        "split_overlap": overlap,
        "train_rows": len(rows_train), "development_rows": len(rows_dev),
        "train_unique_poses": len({row.pose_sha256 for row in rows_train}),
        "development_unique_poses": len({row.pose_sha256 for row in rows_dev}),
        "train_families": sorted({row.family for row in rows_train}),
        "development_families": sorted({row.family for row in rows_dev}),
        "train_hand_states": dict(Counter(row.hand_state for row in rows_train)),
        "development_hand_states": dict(Counter(row.hand_state for row in rows_dev)),
        "train_uids": [row.uid for row in rows_train],
        "development_uids": [row.uid for row in rows_dev],
        "manifest_path": str(paths["manifest"]),
        "evidence_train_path": evidence_meta_train["path"],
        "evidence_validation_path": evidence_meta_dev["path"],
        "gate_route_statistics": {
            "train": dict(Counter(int(x) for e in train_entries for x in e["state_gate"])),
            "development": dict(Counter(int(x) for e in dev_entries for x in e["state_gate"])),
        },
    }
    cache_info = save_dataset_cache(cache_path, train_entries, dev_entries, meta)
    return train_entries, dev_entries, {"source": "built", "path": cache_info["path"],
                                        "sha256": cache_info["sha256"], "meta": meta,
                                        "overlap": overlap}


def batch_sampler(entries, rng):
    groups = {}
    for entry in entries:
        row = entry["item"]["row"]
        groups.setdefault(row.furniture, {}).setdefault(row.hand_state, []).append(entry)
    while True:
        for furniture in rng.sample(tuple(groups), len(groups)):
            labels = groups[furniture]
            batch = [rng.choice(labels[key]) for key in ("rail", "thigh", "hover") for _ in range(2)]
            batch += [rng.choice(labels[key]) for key in ("rail", "thigh")]
            yield batch


def _angle_deg(actual, reference):
    relative = axis_angle_to_matrix(reference).transpose(-1, -2) @ axis_angle_to_matrix(actual)
    cosine = ((relative.diagonal(dim1=-1, dim2=-2).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(cosine.acos())


def _rotation_error_deg(predicted, reference):
    relative = predicted.transpose(-1, -2) @ reference
    cosine = ((relative.diagonal(dim1=-1, dim2=-2).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(cosine.acos())


def _mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(values)) if values else None


@torch.inference_mode()
def evaluate_decoder_model(decoder, resources, dev_entries):
    """Model-only development evaluation (before the geometry refiner)."""
    decoder.eval()
    geometry = HandGeometry(SimpleNamespace(body=resources.body, regions=resources.regions))
    body = resources.body
    records = []
    for entry in dev_entries:
        item = entry["item"]
        row = item["row"]
        asset = resources.assets[row.furniture]
        mesh = resources.meshes[row.furniture]
        state_true = entry["state"]
        state_gate = entry["state_gate"]
        values = input_batch([entry], states=state_gate[None])
        output_pose, trace = decoder(*values, mesh)
        translation = values[1]
        vertices, joints = body(output_pose[0], translation[0])
        ref_joints = item["reference_joints"]
        ref_frames = decoder.frames(item["pose"][None], item["translation"][None])[1]
        pred_frames = decoder.frames(output_pose, translation)[1]
        wrist_errors, elbow_errors, rotation_errors = {}, {}, {}
        for side_index, side in enumerate(SIDES):
            wrist_errors[side] = float((joints[20 + side_index] - ref_joints[20 + side_index]).norm() * 1000.0)
            elbow_errors[side] = float((joints[18 + side_index] - ref_joints[18 + side_index]).norm() * 1000.0)
            rotation_errors[side] = float(_rotation_error_deg(
                pred_frames[0, 20 + side_index], ref_frames[0, 20 + side_index]))
        arm_joint_sides = ((16, 18, 20), (17, 19, 21))
        side_deltas = [
            _angle_deg(output_pose[0, list(indices)], entry["pose"][list(indices)])
            for indices in arm_joint_sides
        ]
        arm_delta_by_side = [float(values.max()) for values in side_deltas]
        arm_joint_max_delta = max(arm_delta_by_side)
        active_pred = [i for i in range(2) if int(state_gate[i]) != 2]
        active_true = [i for i in range(2) if int(state_true[i]) != 2]
        hand_stats = geometry.hand_stats(vertices.detach().cpu().numpy(), asset,
                                         [int(x) for x in state_true.tolist()], sides=(0, 1))
        physical = assess_mesh(vertices.detach().cpu().numpy(), body.faces, asset, body.template)
        hands = {}
        for side_index, side in enumerate(SIDES):
            hand = hand_stats[side]
            state = int(state_true[side_index])
            if state == 0:
                contact_ok = bool(hand["rail"]["contact"])
            elif state == 1:
                contact_ok = bool(hand["thigh_contact"]["semantic_contact"])
            else:
                contact_ok = bool(hand["contact"])
            thigh_semantic = hand.get("thigh_contact", {}).get("semantic_contact")
            strict_two_patch = hand.get("thigh_contact", {}).get("strict_two_patch_support")
            self_pairs = hand.get("self_triangle_pairs", {}) or {}
            furniture_hits = hand.get("furniture_triangle_counts", {}) or {}
            hands[side] = {
                "state_true": state, "state_gate": int(state_gate[side_index]),
                "contact_ok": bool(contact_ok),
                "semantic_thigh_contact": bool(thigh_semantic),
                "strict_two_patch_support": bool(strict_two_patch),
                "thigh_gaps_mm": hand.get("thigh_gap_mm"),
                "thigh_patches": int(hand.get("thigh_patches", 0) or 0),
                "hand_thigh_penetration_mm": float(hand.get("hand_thigh_penetration_mm", 0.0) or 0.0),
                "forearm_torso_pairs": int(sum(v for k, v in self_pairs.items()
                                               if "forearm" in k and "torso" in k)),
                "hand_torso_pairs": int(sum(v for k, v in self_pairs.items()
                                            if "hand" in k and "torso" in k)),
                "body_self_pairs": int(sum(self_pairs.values())),
                "furniture_triangle_hits": int(sum(furniture_hits.values())),
                "rail_collision": bool(any("armrest" in k and v for k, v in furniture_hits.items())),
                "self_clear": bool(float(hand.get("hand_thigh_penetration_mm", 0.0) or 0.0) <= 2.0),
            }
        intersections = physical.get("intersecting_triangles_by_component", {}) or {}
        seat_gaps = physical.get("seat_gap_mm", {}) or {}
        gaps = [float(v) for v in seat_gaps.values() if v is not None]
        collision_free = (not any(intersections.values())
                          and not physical.get("components_enclosed_by_human_mesh")
                          and physical.get("maximum_sampled_penetration_mm", 0.0) <= 0.1
                          and physical.get("ground_penetration_mm", 0.0) <= 0.1)
        body_clear = (all(not bool(h["body_self_pairs"]) for h in hands.values())
                      and all(bool(h["self_clear"]) for h in hands.values()))
        seat_ok = bool(gaps) and -0.1 <= min(gaps) <= 5.0
        records.append({
            "id": row.id, "uid": row.uid, "hand_state": row.hand_state,
            "state_true": state_true.tolist(), "state_gate": state_gate.tolist(),
            "route_match": bool(torch.equal(state_true, state_gate)),
            "hands": hands,
            "hands_both_contact": bool(all(h["contact_ok"] for h in hands.values())),
            "wrist_error_pred_active_mm": _mean([wrist_errors[SIDES[i]] for i in active_pred]),
            "elbow_error_pred_active_mm": _mean([elbow_errors[SIDES[i]] for i in active_pred]),
            "wrist_rotation_error_pred_active_deg": _mean([rotation_errors[SIDES[i]] for i in active_pred]),
            "wrist_error_true_active_mm": _mean([wrist_errors[SIDES[i]] for i in active_true]),
            "elbow_error_true_active_mm": _mean([elbow_errors[SIDES[i]] for i in active_true]),
            "wrist_rotation_error_true_active_deg": _mean([rotation_errors[SIDES[i]] for i in active_true]),
            "arm_joint_max_delta_deg": arm_joint_max_delta,
            "arm_joint_per_side_max_deg": arm_delta_by_side,
            "mpjpe22_mm": float((joints[:22] - ref_joints[:22]).norm(dim=-1).mean() * 1000.0),
            "mpjpe55_mm": float((joints - ref_joints).norm(dim=-1).mean() * 1000.0),
            "collision_free": bool(collision_free),
            "body_clear": bool(body_clear),
            "seat_ok": bool(seat_ok),
            "ground_penetration_mm": float(physical.get("ground_penetration_mm", 0.0)),
            "furniture_intersections": {k: int(v) for k, v in intersections.items() if v},
            "forearm_torso_records": int(any(h["forearm_torso_pairs"] for h in hands.values())),
            "hand_torso_records": int(any(h["hand_torso_pairs"] for h in hands.values())),
            "armrest_collision_records": int(any(h["rail_collision"] for h in hands.values())),
            "hand_thigh_penetration_max_mm": float(max(h["hand_thigh_penetration_mm"] for h in hands.values())),
            "pre_refiner_contact_and_geometry_proxy": bool(
                all(h["contact_ok"] for h in hands.values()) and collision_free
                and body_clear and seat_ok
                and max(h["hand_thigh_penetration_mm"] for h in hands.values()) <= 2.0),
        })
    summary = {
        "n": len(records),
        "hands_both_contact": sum(int(r["hands_both_contact"]) for r in records),
        "collision_free": sum(int(r["collision_free"]) for r in records),
        "body_clear": sum(int(r["body_clear"]) for r in records),
        "seat_ok": sum(int(r["seat_ok"]) for r in records),
        "pre_refiner_contact_and_geometry_proxy": sum(
            int(r["pre_refiner_contact_and_geometry_proxy"]) for r in records),
        "route_match": sum(int(r["route_match"]) for r in records),
        "wrist_error_pred_active_mm": _mean([r["wrist_error_pred_active_mm"] for r in records]),
        "elbow_error_pred_active_mm": _mean([r["elbow_error_pred_active_mm"] for r in records]),
        "wrist_rotation_error_pred_active_deg": _mean(
            [r["wrist_rotation_error_pred_active_deg"] for r in records]),
        "wrist_error_true_active_mm": _mean([r["wrist_error_true_active_mm"] for r in records]),
        "elbow_error_true_active_mm": _mean([r["elbow_error_true_active_mm"] for r in records]),
        "wrist_rotation_error_true_active_deg": _mean(
            [r["wrist_rotation_error_true_active_deg"] for r in records]),
        "arm_joint_max_delta_deg": _mean([r["arm_joint_max_delta_deg"] for r in records]),
        "mpjpe22_mm": _mean([r["mpjpe22_mm"] for r in records]),
        "mpjpe55_mm": _mean([r["mpjpe55_mm"] for r in records]),
        "forearm_torso_records": sum(r["forearm_torso_records"] for r in records),
        "hand_torso_records": sum(r["hand_torso_records"] for r in records),
        "armrest_collision_records": sum(r["armrest_collision_records"] for r in records),
        "hand_thigh_penetration_max_mm": max(r["hand_thigh_penetration_max_mm"] for r in records),
        "thigh_gap_records": [
            {"id": r["id"], "state_true": r["state_true"],
             "patches": {s: r["hands"][s]["thigh_gaps_mm"] for s in SIDES}}
            for r in records if 1 in r["state_true"]],
        "definition": {
            "wrist_elbow_rotation": "predicted decoder pose before geometry refiner vs reference mesh joints/frames",
            "pred_active": "sides where gate_240 predicted rail or thigh",
            "true_active": "sides where manifest rail_contact/thigh_contact is true",
            "contact_and_geometry_proxy": "true-state hand contact + collision_free + body_clear + seat_ok + perimeter penetration <=2mm; not the official independent action score",
        },
    }
    return {"summary": summary, "rows": records}


def _candidate_metadata(decoder, config, config_info, dataset_info, source_info, *, arm, step):
    state = {key: value.detach().cpu().clone() for key, value in decoder.state_dict().items()}
    mapping_keys = sorted(key for key in state if key.startswith("mapping."))
    return {
        "schema": "course6_decoder_candidate_v1",
        "decoder": state,
        "arm": arm,
        "step": int(step),
        "seed": int(config["seed"]),
        "base_checkpoint_sha256": config["base_checkpoint_sha256"],
        "dataset_manifest_sha256": dataset_info["sha256"],
        "source_identity": source_info,
        "mapping_parameter_count": int(sum(state[key].numel() for key in mapping_keys)),
        "mapping_parameter_sha256": _mapping_digest(state),
        "config_sha256": config_info["sha256"],
        "trainable_keys": mapping_keys,
        "loss_weights": dict(config["loss_weights"]),
        "arm_torso_weight": float(config["arm_torso_weight_C" if arm == "C" else "arm_torso_weight_B"]),
    }


def _save_checkpoint(output_dir, step, decoder, optimizer, scheduler, config, config_info,
                     dataset_info, source_info, arm, seed, *, loss_components, gradient_norm,
                     parameter_change_norm, rng_state, torch_rng_state, noise_state, sampler_state,
                     protocol_sha256=None):
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    candidate_dir = output_dir / "candidates"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    candidate = _candidate_metadata(decoder, config, config_info, dataset_info, source_info,
                                    arm=arm, step=step)
    candidate_path = candidate_dir / f"candidate_decoder_step_{step:03d}.pt"
    torch.save(candidate, candidate_path)
    candidate_sha = _file_sha256(candidate_path)
    checkpoint = {
        "schema": "course6_decoder_train_checkpoint_v1",
        "decoder": candidate["decoder"],
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": int(step),
        "seed": int(seed),
        "training_config": {key: config[key] for key in FINETUNE_FIELDS},
        "config_info": config_info,
        "base_checkpoint_sha256": config["base_checkpoint_sha256"],
        "dataset_manifest_sha256": dataset_info["sha256"],
        "source_identity": source_info,
        "loss_components": loss_components,
        "gradient_norm": gradient_norm,
        "parameter_change_norm": parameter_change_norm,
        "rng_state": rng_state,
        "torch_rng_state": torch_rng_state,
        "noise_state": noise_state,
        "sampler_state": sampler_state,
        "candidate_path": str(candidate_path),
        "candidate_sha256": candidate_sha,
        "protocol_sha256": protocol_sha256,
        "arm": arm,
    }
    checkpoint_path = checkpoint_dir / f"decoder_step_{step:03d}.pt"
    torch.save(checkpoint, checkpoint_path)
    return {"checkpoint": str(checkpoint_path), "checkpoint_sha256": _file_sha256(checkpoint_path),
            "candidate": str(candidate_path), "candidate_sha256": candidate_sha,
            "mapping_parameter_sha256": candidate["mapping_parameter_sha256"], "step": step}


def _mapping_state(decoder):
    return {name: value.detach().clone() for name, value in decoder.named_parameters()
            if name.startswith("mapping.")}


def _load_training_checkpoint(path, decoder, optimizer, scheduler):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "course6_decoder_train_checkpoint_v1":
        raise ValueError("Unsupported Course-6 training checkpoint schema")
    decoder.load_state_dict(payload["decoder"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    return payload


def fit(arm, output_dir, *, config_path=None, dataset_cache=None, steps=None, resume=None,
        protocol_path=None, verify_hashes=True, data_root=None, manifest_path=None,
        evidence_train_path=None, evidence_validation_path=None):
    if arm not in ("B", "C"):
        raise ValueError("Course-6 --fit supports only arm B (original loss) or arm C (arm-torso loss)")
    preflight("decoder", protocol_path, output_dir)
    config, config_info = read_finetune_config(config_path)
    paths = default_data_paths(data_root=data_root, manifest_path=manifest_path,
                               evidence_train_path=evidence_train_path,
                               evidence_validation_path=evidence_validation_path)
    root = paths["root"]
    output_dir = Path(output_dir).resolve()
    if not output_dir.is_relative_to(root) or output_dir.is_relative_to(root / "outputs/training"):
        raise ValueError("Course-6 output directory must be a new project-internal experiment directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume is not None:
        if (output_dir / "run.json").is_file() and not (Path(resume).parent.parent == output_dir):
            raise FileExistsError("Refusing to resume into a different populated output directory")
    elif (output_dir / "run.json").is_file() or (output_dir / "training_summary.json").is_file():
        raise FileExistsError("Course-6 output directory already contains a completed run")
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(int(config["seed"]))
    model = UnifiedV1()
    rows_train = load_manifest_rows("train", manifest_path=paths["manifest"],
                                    data_root=root, verify_hashes=False)
    rows_dev = load_manifest_rows("validation", manifest_path=paths["manifest"],
                                  data_root=root, verify_hashes=False)
    resources = build_resources(model, rows_train + rows_dev, config, data_root=root)
    dataset_cache = Path(dataset_cache or (output_dir / "work/dataset_cache.pt")).resolve()
    train_entries, dev_entries, dataset_info = _prepare_or_load_dataset(
        model, resources, config, dataset_cache, verify_hashes=verify_hashes,
        data_root=root, manifest_path=paths["manifest"],
        evidence_train_path=paths["evidence_train"],
        evidence_validation_path=paths["evidence_validation"])
    source_info = source_identity()
    protocol_sha = _file_sha256(protocol_path) if protocol_path and Path(protocol_path).is_file() else None
    decoder = resources.decoder
    mapping_params = [p for name, p in decoder.named_parameters() if name.startswith("mapping.")]
    nonzero_params = [p for name, p in decoder.named_parameters() if not name.startswith("mapping.")]
    if len(nonzero_params) != 0 or sum(p.numel() for p in mapping_params) != EXPECTED_MAPPING_PARAMETERS:
        raise ValueError("Only the 12,391 mapping parameters may be trainable")
    optimizer = torch.optim.AdamW(mapping_params, lr=float(config["learning_rate"]),
                                  weight_decay=float(config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["scheduler_t_max"]), eta_min=float(config["min_lr"]))
    target_steps = int(steps if steps is not None else config["steps"])
    checkpoint_steps = sorted({int(s) for s in config["checkpoint_steps"] if int(s) <= target_steps})
    if target_steps not in checkpoint_steps:
        checkpoint_steps.append(target_steps)
        checkpoint_steps = sorted(set(checkpoint_steps))
    initial_mapping = _mapping_state(decoder)
    initial_mapping_hash = _mapping_digest(initial_mapping)
    initial_state_hash = state_hash(decoder.state_dict())
    frozen_before = {name: p.detach().clone() for name, p in decoder.named_parameters()
                     if not name.startswith("mapping.")}
    rng_sampler = Random(int(config["seed"]))
    noise_generator = torch.Generator().manual_seed(int(config["seed"]) + 1)
    sampler = batch_sampler(train_entries, rng_sampler)
    start_step = 1
    resume_payload = None
    if resume is not None:
        resume_payload = torch.load(resume, map_location="cpu", weights_only=False)
        if resume_payload.get("schema") != "course6_decoder_train_checkpoint_v1":
            raise ValueError("Unsupported resume checkpoint")
        if resume_payload.get("arm") != arm:
            raise ValueError("Resume checkpoint arm differs")
        if resume_payload.get("base_checkpoint_sha256") != config["base_checkpoint_sha256"]:
            raise ValueError("Resume checkpoint base differs")
        if resume_payload.get("dataset_manifest_sha256") != dataset_info["sha256"]:
            raise ValueError("Resume checkpoint dataset differs")
        decoder.load_state_dict(resume_payload["decoder"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer"])
        scheduler.load_state_dict(resume_payload["scheduler"])
        torch.set_rng_state(resume_payload["torch_rng_state"])
        noise_generator.set_state(resume_payload["noise_state"])
        start_step = int(resume_payload["step"]) + 1
        # batch_sampler keeps a precomputed furniture order inside its generator frame;
        # replaying the recorded completed steps restores that frame and the exact next batch.
        for _ in range(int(resume_payload["step"])):
            next(sampler)
    model_state = {"model": model, "resources": resources}
    log_path = output_dir / "training_log.jsonl"
    log_rows = []
    arm_torso_weight = float(config["arm_torso_weight_C" if arm == "C" else "arm_torso_weight_B"])
    arm_supervisor = resources.arm_torso if arm == "C" else None
    started = perf_counter()
    last_gradient = 0.0
    last_components = {}
    checkpoint_records = []
    development_records = {}

    def evaluate_dev(step):
        evaluated = evaluate_decoder_model(decoder, resources, dev_entries)
        dev_path = output_dir / "development" / f"model_step_{step:03d}.json"
        dev_path.parent.mkdir(parents=True, exist_ok=True)
        dev_path.write_text(json.dumps(evaluated, indent=2, ensure_ascii=False,
                                       allow_nan=False) + "\n", encoding="utf-8")
        development_records[step] = evaluated["summary"]
        return dev_path

    def save_state(step):
        nonlocal last_gradient, last_components
        saved = _save_checkpoint(
            output_dir, step, decoder, optimizer, scheduler, config, config_info, dataset_info,
            source_info, arm, int(config["seed"]),
            loss_components=last_components, gradient_norm=last_gradient,
            parameter_change_norm=float(sum((p.detach() - initial_mapping[name]).norm().square()
                                            for name, p in decoder.named_parameters()
                                            if name.startswith("mapping.")).sqrt()),
            rng_state=rng_sampler.getstate(),
            torch_rng_state=torch.get_rng_state(),
            noise_state=noise_generator.get_state(),
            sampler_state=rng_sampler.getstate(),
            protocol_sha256=protocol_sha)
        checkpoint_records.append(saved)
        dev_path = evaluate_dev(step)
        saved["development_model"] = str(dev_path)
        checkpoint_records[-1] = saved
        return saved

    if start_step == 1 and 0 in checkpoint_steps:
        evaluate_dev(0)
        save_state(0)
    phase = "recovery" if resume else ("short" if target_steps < config["steps"] else "formal")
    with attempt("decoder", protocol_path, output_dir, phase, target_steps - start_step + 1, digest=protocol_sha) as update:
        for step in range(start_step, target_steps + 1):
            batch = next(sampler)
            batch_rows = [entry["item"]["row"] for entry in batch]
            categories = Counter(row.hand_state for row in batch_rows)
            active_true_arms = int(sum(int(x) != 2 for entry in batch for x in entry["state"].tolist()))
            active_sides = []
            decoder.train()
            optimizer.zero_grad(set_to_none=True)
            loss, parts = training_loss(
                decoder, resources, batch, noise=noise_generator,
                loss_weights=config["loss_weights"],
                arm_torso_loss=arm_supervisor, arm_torso_weight=arm_torso_weight)
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Nonfinite training loss at step {step}")
            loss.backward()
            preclip_norm = float(torch.nn.utils.clip_grad_norm_(
                mapping_params, float(config["gradient_clip"]), error_if_nonfinite=True))
            grad_norms = {name: float(parameter.grad.norm()) if parameter.grad is not None else 0.0
                          for name, parameter in decoder.named_parameters()}
            lr = float(optimizer.param_groups[0]["lr"])
            update(optimizer)
            scheduler.step()
            change_norm = float(sum((p.detach() - initial_mapping[name]).norm().square()
                                    for name, p in decoder.named_parameters()
                                    if name.startswith("mapping.")).sqrt())
            row_log = {
                "step": step, "arm": arm, "loss": float(loss.detach()), "gradient_norm": preclip_norm,
                "learning_rate": lr, "parameter_change_norm": change_norm,
                "parameters": {key: (float(value.detach()) if torch.is_tensor(value) and value.numel() == 1 else None)
                               for key, value in parts.items() if key in LOSS or key == "arm_torso"},
                "arm_torso_details": {key: (float(value.detach()) if torch.is_tensor(value) and value.numel() == 1 else None)
                                      for key, value in parts.items() if key.startswith("arm_") and key != "arm_torso"},
                "mapping_gradient_norms": grad_norms,
                "batch": {
                    "furniture": sorted({row.furniture for row in batch_rows}),
                    "sample_uids": [row.uid for row in batch_rows],
                    "categories": dict(categories),
                    "unique_samples": len({row.uid for row in batch_rows}),
                    "unique_poses": len({row.pose_sha256 for row in batch_rows}),
                    "active_true_arms": active_true_arms,
                    "sample_categories": [row.hand_state for row in batch_rows],
                },
                "elapsed_s": perf_counter() - started,
            }
            log_rows.append(row_log)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row_log, ensure_ascii=False, allow_nan=False) + "\n")
            last_gradient = preclip_norm
            last_components = row_log["parameters"]
            if step in checkpoint_steps:
                saved = save_state(step)
                print(f"COURSE6_STEP {arm} {step} loss={row_log['loss']:.6f} grad={preclip_norm:.6f} "
                      f"saved={saved['candidate']}", flush=True)
            elif step == 1 or step % 10 == 0:
                print(f"COURSE6_STEP {arm} {step} loss={row_log['loss']:.6f} grad={preclip_norm:.6f}", flush=True)
    final_mapping = _mapping_state(decoder)
    final_mapping_hash = _mapping_digest(final_mapping)
    frozen_unchanged = all(torch.equal(value, p.detach()) for name, value in frozen_before.items()
                           for p in [dict(decoder.named_parameters())[name]])
    final_state_hash = state_hash(decoder.state_dict())
    elapsed = perf_counter() - started
    summary = {
        "schema": "course6_decoder_finetune_run_v1",
        "arm": arm, "complete": True, "target_steps": target_steps, "start_step": start_step,
        "optimizer_steps": target_steps if resume is None else target_steps - start_step + 1,
        "seed": int(config["seed"]), "elapsed_s": elapsed,
        "config": config_info, "dataset": dataset_info, "source_identity": source_info,
        "base_checkpoint_sha256": config["base_checkpoint_sha256"],
        "initial_mapping_parameter_sha256": initial_mapping_hash,
        "final_mapping_parameter_sha256": final_mapping_hash,
        "initial_decoder_state_sha256": initial_state_hash,
        "final_decoder_state_sha256": final_state_hash,
        "mapping_parameters_initial_count": int(sum(p.numel() for p in mapping_params)),
        "mapping_parameter_names": sorted(name for name, _ in decoder.named_parameters() if name.startswith("mapping.")),
        "mapping_parameter_changed": final_mapping_hash != initial_mapping_hash,
        "frozen_parameters_unchanged": frozen_unchanged,
        "frozen_parameter_count": int(sum(p.numel() for p in nonzero_params)),
        "arm_torso_weight": arm_torso_weight,
        "checkpoints": checkpoint_records,
        "development_model_summary_by_step": development_records,
        "training_log": str(log_path),
        "step_logs": len(log_rows),
        "max_gradient_norm": max((row["gradient_norm"] for row in log_rows), default=0.0),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (output_dir / "run.json").write_text(json.dumps({
        "status": "success", "arm": arm, "training_summary": str(output_dir / "training_summary.json"),
        "candidate_checkpoints": checkpoint_records,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
