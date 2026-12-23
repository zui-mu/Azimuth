"""Course-2/8.1 Pose Regression: inspect, zero-update dry-run, real training, and shared-network parity."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter

from training.training_budget import attempt, preflight
import torch

from azimuth.core.assets import asset_path
from azimuth.prediction.unified._core.body import BodyModel
from azimuth.prediction.unified._core.contact_data import load_inputs, read, read_triplet
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.geometry_pilot import parameters
from azimuth.prediction.unified._core.mesh_training import MeshTraining
from azimuth.prediction.unified._core.pose_train import EVAL_JOINTS
from azimuth.prediction.unified._core.upper_surface import mesh_lookup
from training.checkpoints import load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.datasets.pose_regression_dataset import (
    ALLOWED_SPLITS, RegressionResources, RegressionSampler, category, dataset_stats,
    evidence_coverage, load_datasets, prepare_batch, sampling_identity,
)
from training.evaluation.regression_dev import (
    DEV, CHECKPOINT_STEPS, dev_score, evaluate_split, make_context, make_protocol_guard,
)
from training.losses.pose_regression_loss import (
    OUTPUT_ARM, TrainingUpperSurfaceContact, reconstruct_joints, upper_loss,
)
from training.models.pose_regression import (
    EXPECTED_FROZEN_PARAMETERS, EXPECTED_TRAINABLE_PARAMETERS, SharedUpperPose, TrainableUpperPose,
    validate_parameter_split,
)

COURSE_ROOT = Path(__file__).resolve().parents[1]
CASE = COURSE_ROOT / "examples/cases/fresh_rest"
FURNITURE = COURSE_ROOT / "examples/furniture/armchair_high/furniture.json"
CONFIG_PATH = COURSE_ROOT / "configs" / "training" / "pose_regression.yaml"
REGRESSION_CONSUMED = ("variant", "seed", "checkpoint_step", "gradient_clip")
REGRESSION_METADATA = ("schema", "status", "model_class", "shared_inference_network",
                       "checkpoint_sha256", "initializer", "frozen_components",
                       "trainable_components", "loss", "loss_weights", "optimizer",
                       "learning_rate", "weight_decay", "steps", "short_steps",
                       "checkpoint_steps", "variants", "selection", "data", "batch_size",
                       "threads", "device", "authorization_env", "evidence_perturbation",
                       "sampling", "augmentation", "development_guard")
FIT_CONSUMED = ("variant", "seed", "checkpoint_step", "gradient_clip", "learning_rate",
                "weight_decay", "batch_size", "steps", "short_steps", "checkpoint_steps",
                "threads", "device", "loss_weights")
FIT_METADATA = ("schema", "status", "model_class", "shared_inference_network", "checkpoint_sha256",
                "initializer", "frozen_components", "trainable_components", "loss", "optimizer",
                "variants", "selection", "data", "authorization_env", "evidence_perturbation",
                "sampling", "augmentation", "development_guard")
AUTH_ENV = "AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING"
EXPECTED_LOWER_SHA256 = "40b87e7bbc8b0fb15aa4d77c9134ae25cdbcf36ab1d4a77e2bb2fe16b0bee9b2"
EXPECTED_INITIALIZER_STEP = 1200
EXPECTED_LOSS_WEIGHTS = dict(
    pose=.20, joints=.70, wrists=.42, palm=.45, palm_normal=.11, projection=.30,
    rail_positive=.28, rail_negative=.20, hand_state=.12, pair_hand=.15, surface=.25,
    ik_regularization=.015)
CHECKPOINT_SCHEMA = "course81_regression_checkpoint_v1"


def _config():
    config, meta = load_training_config(CONFIG_PATH)
    fields = validate_fields(config, consumed=REGRESSION_CONSUMED, metadata=REGRESSION_METADATA,
                             required=("variant", "seed", "checkpoint_step", "gradient_clip"))
    if config["variant"] not in ("regress", "ik") or type(config["seed"]) is not int:
        raise ValueError("Pose Regression variant/seed invalid")
    if type(config["checkpoint_step"]) is not int or config["checkpoint_step"] < 1 or config["gradient_clip"] <= 0:
        raise ValueError("Pose Regression checkpoint_step/gradient_clip invalid")
    return config, {"meta": meta, **fields}


def _fit_config(config_path=None):
    path = Path(config_path).resolve() if config_path is not None else CONFIG_PATH
    config, meta = load_training_config(path)
    fields = validate_fields(config, consumed=FIT_CONSUMED, metadata=FIT_METADATA,
                             required=FIT_CONSUMED)
    if config["variant"] != "regress":
        raise ValueError("Course-8.1 only trains the Regression regress branch")
    if type(config["seed"]) is not int or config["seed"] != 91423:
        raise ValueError("Pose Regression seed must match the frozen historical seed 91423")
    if config["device"] != "cpu" or type(config["threads"]) is not int or config["threads"] < 1:
        raise ValueError("Pose Regression training requires CPU with positive threads")
    if type(config["batch_size"]) is not int or config["batch_size"] != 8:
        raise ValueError("Pose Regression batch_size must remain 8")
    if config["gradient_clip"] <= 0 or config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Pose Regression optimizer hyperparameters invalid")
    if config["short_steps"] != 12 or config["steps"] != 1200:
        raise ValueError("Pose Regression short_steps/formal steps must remain 12/1200")
    if list(config["checkpoint_steps"]) != [300, 600, 900, 1200]:
        raise ValueError("Pose Regression checkpoint steps must remain 300/600/900/1200")
    if config["loss_weights"] != EXPECTED_LOSS_WEIGHTS:
        raise ValueError("Pose Regression loss weights differ from the frozen loss semantics")
    return config, {"meta": meta, **fields}


def _load_model(config, checkpoint=None):
    if checkpoint is not None:
        path = Path(checkpoint)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved.get("variant") != config["variant"]:
            raise ValueError("Candidate checkpoint variant differs from training config")
        body = BodyModel(asset_path("smplx_neutral"))
        model = TrainableUpperPose.from_regression_checkpoint(body, saved, trainable=False)
        model.eval()
        return model, body, saved, {
            "name": "candidate", "path": str(path), "bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    saved, identity = load_checkpoint("regress900")
    if saved.get("variant") != config["variant"] or saved.get("step") != config["checkpoint_step"]:
        raise ValueError("Frozen regression checkpoint disagrees with training config")
    body = BodyModel(asset_path("smplx_neutral"))
    model = TrainableUpperPose(body, saved["model_state"])
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    return model, body, saved, identity


def inspect():
    config, config_info = _config()
    model, body, saved, identity = _load_model(config)
    return {
        "stage": "inspect",
        "checkpoint": identity,
        "config": config_info,
        "variant": saved.get("variant"),
        "step": saved.get("step"),
        "model_class": f"{TrainableUpperPose.__module__}.{TrainableUpperPose.__qualname__}",
        "shared_inference_class": f"{SharedUpperPose.__module__}.{SharedUpperPose.__qualname__}",
        "all_parameters": parameter_summary(model),
        "trainable_parameter_count": sum(p.numel() for p in model.trainable_parameters()),
        "frozen_parameter_count": sum(p.numel() for p in model.frozen_parameters()),
        "trainable_prefixes": sorted({name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad}),
        "optimizer_steps": 0,
        "updated": False,
    }


def dry_run():
    config, config_info = _config()
    model, body, saved, identity = _load_model(config)
    asset = read(FURNITURE)
    regions = read(asset_path("unified.palm_regions"))
    triplet = read_triplet(CASE, FURNITURE)
    images_u8, cameras = load_inputs(triplet)
    images = images_u8[None].float()[0] / 127.5 - 1.0
    images = images[None]
    cameras = cameras[None]
    boxes, box_mask, supports = contact_geometry_inputs(asset, 1, "cpu")
    model.train()
    for p in model.trainable_parameters():
        p.requires_grad_(True)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    before_hash = state_hash(model.state_dict())
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        raw, details = model(images, cameras, boxes, box_mask, supports, evidence={})
        upper = details["upper"]
        pose = upper["final_pose"].detach()
        translation = upper["translation"].detach()
        joints = reconstruct_joints(body, pose, translation).detach()
    contact = TrainingUpperSurfaceContact(body, regions)
    mesh = MeshTraining(body, asset, representative_count=144,
                        extra_indices=contact.extra_indices.tolist())
    palm_ids = torch.stack([
        mesh_lookup(mesh, getattr(contact, f"{side}_{part}"))
        for side in ("left", "right") for part in ("heel", "radial", "ulnar")
    ]).reshape(2, 3, -1)
    reference = mesh.vertices(pose, translation).detach()
    packed = (
        images, cameras,
        torch.zeros(1, 3, len(EVAL_JOINTS), 2),
        torch.ones(1, 3, len(EVAL_JOINTS), dtype=torch.bool),
        pose, translation, joints, reference,
        torch.zeros(1, 2, dtype=torch.bool), torch.zeros(1, 2, dtype=torch.bool), None,
    )
    generator = torch.Generator().manual_seed(config["seed"] + 1)
    noise = torch.Generator().manual_seed(config["seed"] + 23)
    model.train()
    loss, terms = upper_loss(
        model, body, contact, packed, asset, mesh, palm_ids, generator,
        evidence={}, rail_known=torch.ones(1, 2, dtype=torch.bool),
        thigh_known=torch.ones(1, 2, dtype=torch.bool), pairs=[], noise=noise,
    )
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),
                                                    config["gradient_clip"], error_if_nonfinite=True)
    trainable_grads = {
        name: {"finite": bool(p.grad is not None and torch.isfinite(p.grad).all()),
               "norm": float(p.grad.norm()) if p.grad is not None else None}
        for name, p in model.named_parameters() if p.requires_grad
    }
    frozen_with_grad = [name for name, p in model.named_parameters()
                        if not p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0]
    unchanged = all(torch.equal(value, before[name]) for name, value in model.named_parameters())
    return {
        "stage": "dry-run",
        "checkpoint": identity,
        "config": config_info,
        "variant": saved.get("variant"),
        "step": saved.get("step"),
        "optimizer_steps": 0,
        "updated": False,
        "parameters_unchanged": unchanged,
        "parameter_state_unchanged": state_hash(model.state_dict()) == before_hash,
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "trainable_gradients": trainable_grads,
        "frozen_parameters_with_grad": frozen_with_grad,
        "frozen_parameters_unchanged": unchanged,
        "parts": {key: float(value.detach()) for key, value in terms.items()
                  if isinstance(value, torch.Tensor)},
        "fixture": "fresh_rest real RGB + armchair_high CAD; synthetic reference batch from fixed initial pose (not historical supervision)",
        "batch_shape": {"images": list(images.shape), "cameras": list(cameras.shape),
                        "supports": list(supports.shape), "pose": list(pose.shape)},
        "trainable_components": ["regressors", "states"],
        "frozen_component": "backbone",
        "shared_model_class": f"{SharedUpperPose.__module__}.{SharedUpperPose.__qualname__}",
        "pixel_visibility_note": "zero pixels/visibility dry-run fixture; objective structure and gradients only",
    }


def evaluate(checkpoint=None):
    config, config_info = _config()
    model, body, saved, identity = _load_model(config, checkpoint=checkpoint)
    asset = read(FURNITURE)
    regions = read(asset_path("unified.palm_regions"))
    triplet = read_triplet(CASE, FURNITURE)
    images_u8, cameras = load_inputs(triplet)
    images = (images_u8[None].float()[0] / 127.5 - 1.0)[None]
    cameras = cameras[None]
    boxes, box_mask, supports = contact_geometry_inputs(asset, 1, "cpu")
    contact = TrainingUpperSurfaceContact(body, regions)
    mesh = MeshTraining(body, asset, representative_count=144,
                        extra_indices=contact.extra_indices.tolist())
    with torch.inference_mode():
        raw, details = model(images, cameras, boxes, box_mask, supports, evidence={})
        upper = details["upper"]
        pose, trans = upper["final_pose"], upper["translation"]
        joints = reconstruct_joints(body, pose, trans)
        vertices = mesh.vertices(pose, trans)
    return {
        "stage": "evaluate",
        "evaluation_scope": "single real-course RGB/CAD smoke; no historical 541-group re-score in Course-2",
        "checkpoint": identity,
        "config": config_info,
        "variant": saved.get("variant"),
        "step": saved.get("step"),
        "output_pose_shape": list(pose.shape),
        "output_joints_shape": list(joints.shape),
        "mesh_shape": list(vertices.shape),
        "finite": bool(torch.isfinite(pose).all() and torch.isfinite(vertices).all()),
        "optimizer_steps": 0,
        "updated": False,
        "historical_metrics_not_replayed": {
            "development_groups": 48, "evaluation_groups": 541,
            "selection": "validation guard rank; regress step 900 selected",
        },
    }


def _state_sha(state):
    return state_hash(state)


def ensure_finite(value, label):
    if not bool(torch.isfinite(value) if isinstance(value, torch.Tensor) else torch.isfinite(torch.tensor(float(value)))):
        raise FloatingPointError(f"Non-finite Regression value: {label}")
    return value


def checkpoint_selection(step, proof, best_rank=None, best_step=None, *, short=False):
    eligible = bool(proof["passed"] or short)
    rank = tuple(proof["rank"])
    selected = bool(eligible and (best_rank is None or rank > tuple(best_rank)))
    new_rank = rank if selected else best_rank
    new_step = step if selected else best_step
    decision = {
        "step": step, "eligible": eligible, "passed": bool(proof["passed"]), "rank": list(rank),
        "selected": selected, "selected_step_after": new_step,
        "selection_rule": "guard-passing checkpoints only (short selects final); lexicographic rank maximum; NO_ELIGIBLE_CHECKPOINT if none",
        "checks": proof["checks"], "hands": proof["hands"],
    }
    return selected, new_rank, new_step, decision


def selection_status(short, selected_step):
    return "complete" if short or selected_step is not None else "NO_ELIGIBLE_CHECKPOINT"


def _clone_state(state):
    return {name: value.detach().clone() for name, value in state.items()}


def _copy_checkpoint(payload):
    return copy.deepcopy(payload)


def _save_torch(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    torch.save(_copy_checkpoint(payload), pending)
    pending.replace(path)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _generic_graph_count(model):
    return {
        "all_parameters": parameter_summary(model),
        "trainable_parameter_count": sum(p.numel() for p in model.trainable_parameters()),
        "frozen_parameter_count": sum(p.numel() for p in model.frozen_parameters()),
        "trainable_names": sorted(name for name, p in model.named_parameters() if p.requires_grad),
        "frozen_names_count": sum(1 for _, p in model.named_parameters() if not p.requires_grad),
    }


def _trainable_hashes(model):
    return {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}


def _update_norm(model, before):
    total = 0.0
    for name, parameter in model.named_parameters():
        if name in before:
            delta = (parameter.detach() - before[name]).float()
            total += float(delta.square().sum())
    return total ** 0.5


def _invariant(resources, model):
    model.eval()
    identities = []
    with torch.inference_mode():
        for split in DEV:
            for item in resources.items[split][:4]:
                asset = resources.assets[item["row"].furniture]
                rgb = item["images"][None].float() / 127.5 - 1.0
                geometry = contact_geometry_inputs(asset, 1, rgb.device)
                cue = {key: value[None] for key, value in item["evidence"].items()}
                actual, _ = model(rgb, item["camera"][None], *geometry, evidence=cue)
                expected, _ = model.backbone(rgb, item["camera"][None], *geometry, evidence=cue)
                q, t = parameters(actual, model.checkpoint_stats())
                ref_q, ref_t = parameters(expected, model.checkpoint_stats())
                locked_joints = [joint for joint in range(55) if joint not in OUTPUT_ARM]
                identities.append(dict(
                    uid=item["row"].uid,
                    moved_upper_rad=float((q - ref_q).abs().max()),
                    lower_rad=float((q[:, locked_joints] - ref_q[:, locked_joints]).abs().max()),
                    root_mm=float((t - ref_t).abs().max() * 1000.0)))
    return dict(rows=identities,
                preserved=all(row["lower_rad"] <= 2e-6 and row["root_mm"] <= 0.002 for row in identities))


def _checkpoint_payload(model, optimizer, sampler, rng, aug, noise, step, *,
                       protocol_sha256, protocol_path, initializer, data_identity, config_meta,
                       source_identity, samples, rank, passed, selected_step, selection,
                       initializer_identity):
    state = _clone_state(model.state_dict())
    stats_keys = ("backbone.base.target_mean", "backbone.base.target_scale", "backbone.base.fixed_pose")
    stats_state = {key: state[key] for key in stats_keys if key in state}
    return {
        "schema": CHECKPOINT_SCHEMA,
        "model_version": "upper_regress_v1",
        "variant": "regress",
        "model_class": f"{TrainableUpperPose.__module__}.{TrainableUpperPose.__qualname__}",
        "shared_inference_network": f"{SharedUpperPose.__module__}.{SharedUpperPose.__qualname__}",
        "step": int(step),
        "seed": 91423,
        "protocol": protocol_sha256,
        "protocol_path": str(protocol_path) if protocol_path else None,
        "model_state": state,
        "optimizer_state": copy.deepcopy(optimizer.state_dict()),
        "rng_state": rng.getstate(),
        "augmentation": aug.get_state(),
        "noise": noise.get_state(),
        "torch_rng_state": torch.random.get_rng_state(),
        "samples": dict(samples),
        "sample_counts": dict(samples),
        "sampler_state": sampler.state_summary(),
        "initializer": initializer,
        "initializer_identity": initializer_identity,
        "parameter_counts": {
            "trainable": sum(p.numel() for p in model.trainable_parameters()),
            "frozen": sum(p.numel() for p in model.frozen_parameters()),
            "total": sum(p.numel() for p in model.parameters()),
        },
        "output_stats_sha256": _state_sha(stats_state),
        "model_state_sha256": _state_sha(state),
        "config_sha256": config_meta.get("sha256"),
        "data_identity": data_identity,
        "source_identity_sha256": sha256(json.dumps(source_identity, sort_keys=True).encode()).hexdigest(),
        "rank": rank,
        "passed": passed,
        "selected_step": selected_step,
        "selection": selection,
    }


def _source_files():
    root = COURSE_ROOT
    files = ["main.py", "configs/training/pose_regression.yaml", "training/train_regression.py",
             "training/models/pose_regression.py", "training/datasets/pose_regression_dataset.py",
             "training/evaluation/regression_dev.py", "training/losses/pose_regression_loss.py",
             "training/losses/upper_surface_training.py"]
    files += sorted(str(path.relative_to(root)).replace("\\", "/")
                    for path in (root / "src").rglob("*.py"))
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in files}


def _load_protocol(path):
    if path is None:
        return None, None
    protocol_path = Path(path).resolve()
    payload = read(protocol_path)
    if payload.get("status") != "FROZEN":
        raise ValueError("Training requires a frozen protocol with status=FROZEN")
    return payload, {
        "path": str(protocol_path), "sha256": sha256(protocol_path.read_bytes()).hexdigest(),
        "created_utc": payload.get("created_utc"), "status": payload["status"],
    }


def fit(*, data_root, manifest, stage1_root, evidence_root, initializer, out_dir, steps=None,
        resume=False, checkpoint=None, config_path=None, threads=None, protocol_path=None,
        smplx_path=None, palm_regions_path=None):
    config, config_info = _fit_config(config_path)
    if os.environ.get(AUTH_ENV) != "1":
        raise PermissionError(f"Real Regression training requires {AUTH_ENV}=1")
    preflight("regression", protocol_path, out_dir)
    target = int(steps if steps is not None else config["steps"])
    if target < 1:
        raise ValueError("--steps must be positive")
    short = target <= config["short_steps"]
    if target != config["short_steps"] and target != config["steps"] and not short:
        # Keep formal evaluation nodes bounded; other budgets remain explicit tests.
        pass
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite existing training output: {out_dir}")
    if resume and checkpoint is None and not (out_dir / "last.pt").is_file():
        raise FileNotFoundError(f"Resume requires --checkpoint or {out_dir / 'last.pt'}")
    if checkpoint is not None and not resume:
        raise ValueError("--checkpoint is only accepted with --resume")
    if not short and not resume:
        short_receipt = out_dir.parent / "short" / "receipt.json"
        if not short_receipt.is_file():
            raise ValueError("Formal Regression training requires a passing short receipt")
        short_proof = read(short_receipt)
        if not short_proof.get("passed"):
            raise ValueError("Short Regression run did not pass")
    protocol_payload, protocol_meta = _load_protocol(protocol_path)
    if protocol_payload is not None and protocol_payload.get("initializer", {}).get("sha256") != sha256(
            Path(initializer).read_bytes()).hexdigest():
        raise ValueError("Initializer hash differs from frozen protocol")
    initializer_path = Path(initializer).resolve()
    if not initializer_path.is_file():
        raise FileNotFoundError(initializer_path)
    initializer_sha = sha256(initializer_path.read_bytes()).hexdigest()
    if initializer_sha != EXPECTED_LOWER_SHA256:
        raise ValueError("Course-8.1 real initialization must use the frozen lower-body step-1200 checkpoint")
    initializer_payload = torch.load(initializer_path, map_location="cpu", weights_only=False)
    if initializer_payload.get("variant") != "frozen" or initializer_payload.get("step") != EXPECTED_INITIALIZER_STEP:
        raise ValueError("Initializer must be variant=frozen step=1200")
    initializer_identity = {"path": str(initializer_path), "sha256": initializer_sha,
                            "variant": initializer_payload.get("variant"), "step": initializer_payload.get("step")}
    data_root = Path(data_root).resolve()
    manifest = Path(manifest).resolve()
    stage1_root = Path(stage1_root).resolve()
    evidence_root = Path(evidence_root).resolve()
    datasets, evidence, data_identity = load_datasets(
        stage1_root=stage1_root, manifest=manifest, data_root=data_root,
        evidence_root=evidence_root, verify=True)
    data_identity = {**data_identity, "sampling_identity": sampling_identity(datasets),
                     "dataset_stats": {
                         "train": dataset_stats(datasets["old_train"] + datasets["new_train"]),
                         "old_train": dataset_stats(datasets["old_train"]),
                         "new_train": dataset_stats(datasets["new_train"]),
                         "old_validation": dataset_stats(datasets["old_validation"]),
                         "new_validation": dataset_stats(datasets["new_validation"]),
                     }}
    for split in ALLOWED_SPLITS:
        data_identity.setdefault("evidence_coverage", {})[split] = evidence_coverage(evidence[split], datasets[split])
    resources = RegressionResources(datasets, evidence, body_path=smplx_path,
                                    palm_regions_path=palm_regions_path, splits=ALLOWED_SPLITS)
    context = make_context(resources.body, resources.regions)
    if protocol_payload is None:
        guard_protocol = make_protocol_guard(datasets, resources.assets)
    else:
        guard_source = protocol_payload.get("development_evaluator", protocol_payload)
        guard_protocol = {key: guard_source[key] for key in ("lower_guard", "hand_guard", "hand_labels")}
    if protocol_payload is not None:
        expected_guard = make_protocol_guard(datasets, resources.assets)
        for key in ("lower_guard", "hand_guard", "hand_labels"):
            if guard_protocol[key] != expected_guard[key]:
                raise ValueError(f"Frozen development guard differs from loaded data: {key}")
    out_dir.mkdir(parents=True, exist_ok=resume)
    if threads is not None:
        torch.set_num_threads(threads)
    elif config["threads"] != torch.get_num_threads():
        torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    rng = Random(config["seed"])
    aug = torch.Generator().manual_seed(config["seed"] + 11)
    noise = torch.Generator().manual_seed(config["seed"] + 23)
    if resume:
        resume_path = Path(checkpoint).resolve() if checkpoint is not None else (out_dir / "last.pt").resolve()
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved.get("schema") != CHECKPOINT_SCHEMA or saved.get("variant") != "regress":
            raise ValueError("Resume checkpoint has an invalid Regression schema/variant")
        model = TrainableUpperPose.from_regression_checkpoint(resources.body, saved, trainable=True)
        optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
        optimizer.load_state_dict(saved["optimizer_state"])
        rng.setstate(saved["rng_state"])
        aug.set_state(saved["augmentation"])
        noise.set_state(saved["noise_state"] if "noise_state" in saved else saved["noise"])
        torch.random.set_rng_state(saved["torch_rng_state"])
        start_step = int(saved["step"]) + 1
        samples = Counter(saved.get("samples", {}))
        best_rank = tuple(saved["rank"]) if saved.get("rank") is not None else None
        best_step = saved.get("selected_step")
        history = []
        if (out_dir / "history.json").is_file():
            stored = read(out_dir / "history.json")
            history = stored if isinstance(stored, list) else stored.get("history", [])
        progress_mode = "a"
    else:
        model = TrainableUpperPose.from_lower_checkpoint(resources.body, initializer_path)
        optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
        start_step = 1
        samples = Counter()
        best_rank = None
        best_step = None
        history = []
        progress_mode = "w"
    validate_parameter_split(model)
    initial_state = _clone_state(model.state_dict())
    initial_hash = _state_sha(initial_state)
    initial_summary = _generic_graph_count(model)
    print("REGRESSION_PARAMS", initial_summary["trainable_parameter_count"],
          initial_summary["frozen_parameter_count"], initial_summary["all_parameters"]["parameter_count"], flush=True)
    sampler = RegressionSampler(resources)
    if protocol_meta is None:
        protocol_sha = sha256(json.dumps(guard_protocol, sort_keys=True).encode()).hexdigest()
    else:
        protocol_sha = protocol_meta["sha256"]
    run_record = {
        "schema": "course81_regression_run_v1",
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "variant": "regress", "mode": "short" if short else "formal",
        "target_steps": target, "out_dir": str(out_dir),
        "config": config_info, "initializer": initializer_identity,
        "protocol": protocol_meta, "protocol_sha256": protocol_sha,
        "data_identity": data_identity, "source_identity": _source_files(),
        "parameter_counts": {"trainable": EXPECTED_TRAINABLE_PARAMETERS,
                             "frozen": EXPECTED_FROZEN_PARAMETERS,
                             "total": EXPECTED_TRAINABLE_PARAMETERS + EXPECTED_FROZEN_PARAMETERS},
    }
    _write_json(out_dir / "run.json", run_record)
    _write_json(out_dir / "data_summary.json", data_identity)
    if not resume:
        _write_json(out_dir / "history.json", [])
    # Open progress after initialization; resume appends to its own log.
    progress = (out_dir / "progress.jsonl").open(progress_mode, encoding="utf-8")
    index_map = {split: {id(item): index for index, item in enumerate(resources.items[split])}
                 for split in ALLOWED_SPLITS}
    initial_trainable = _clone_state({name: value for name, value in model.named_parameters() if value.requires_grad})
    initial_frozen = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    initial_invariant = _invariant(resources, model) if short else None
    if short:
        _write_json(out_dir / "initial_invariant.json", initial_invariant)
    begin = perf_counter()
    completed = start_step - 1
    last_step_loss = None
    last_step_terms = None
    gradient_records = []
    checkpoint_decisions = []
    dev_steps = [step for step in config["checkpoint_steps"] if step <= target]
    if target not in dev_steps:
        dev_steps.append(target)
    try:
        phase = "recovery" if resume else ("short" if short else "formal")
        with attempt("regression", protocol_path, out_dir, phase, target - start_step + 1, digest=protocol_sha) as update:
            for step in range(start_step, target + 1):
                step_before = perf_counter()
                key, items, pairs, bank = sampler.sample(step, rng)
                count_key = f"{bank}/{category(resources.assets[key], items[0]['row'])}"
                samples[count_key] += len(items)
                samples.update(f"appearance/{bank}/{item['row'].appearance}" for item in items)
                packed, asset, mesh, palms, _, options = prepare_batch(
                    resources, key, items, pairs, aug, noise)
                thigh_known = torch.stack([item["thigh_known"] for item in items])
                optimizer.zero_grad(set_to_none=True)
                model.train()
                raw_loss, terms = upper_loss(
                    model, resources.body, resources.contact, packed, asset, mesh, palms, aug,
                    evidence=options["evidence"], rail_known=options["rail_known"],
                    thigh_known=thigh_known, pairs=pairs, noise=noise)
                loss = ensure_finite(raw_loss, f"loss at step {step}")
                trainable_before = _trainable_hashes(model)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"],
                                                      error_if_nonfinite=True)
                ensure_finite(norm, f"gradient norm at step {step}")
                frozen_grads = [name for name, parameter in model.named_parameters()
                                if not parameter.requires_grad and parameter.grad is not None
                                and bool(parameter.grad.abs().sum() > 0)]
                if frozen_grads:
                    raise FloatingPointError(f"Frozen backbone received gradient: {frozen_grads[:4]}")
                gradients = {
                    prefix: float(sum((parameter.grad.square().sum() for name, parameter in model.named_parameters()
                                       if name.startswith(prefix) and parameter.grad is not None), torch.zeros(()))) ** 0.5
                    for prefix in ("regressors.", "states.", "ik.")
                }
                update(optimizer)
                update_norm = _update_norm(model, trainable_before)
                ensure_finite(update_norm, f"parameter update at step {step}")
                for name, parameter in model.named_parameters():
                    if not bool(torch.isfinite(parameter).all()):
                        raise FloatingPointError(f"Non-finite Regression parameter after update: {name}")
                completed = step
                last_step_loss = float(loss.detach())
                last_step_terms = {name: float(value.detach()) for name, value in terms.items()
                                   if isinstance(value, torch.Tensor)}
                split_for_bank = "old_train" if bank == "old" else "new_train"
                batch_indices = [index_map[split_for_bank][id(item)] for item in items]
                sample_ids = [item["row"].uid for item in items]
                record = {
                    "step": step,
                    "batch_indices": batch_indices,
                    "sample_ids": sample_ids,
                    "asset_id": Path(key).as_posix(),
                    "old_or_new": bank,
                    "pair_indices": [[int(a), int(b)] for a, b in pairs],
                    "loss": last_step_loss,
                    "sub_losses": last_step_terms,
                    "gradient_norm": float(norm),
                    "gradients": gradients,
                    "parameter_update": update_norm,
                    "elapsed_s": perf_counter() - step_before,
                    "finite": True,
                    "frozen_with_grad": False,
                }
                progress.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                progress.flush()
                gradient_records.append(record)
                if step == 1 or step == target or step % 50 == 0:
                    print("REGRESSION_STEP", step, target, bank, f"{last_step_loss:.12f}",
                          f"norm={float(norm):.6f}", flush=True)
                if step in dev_steps:
                    reports = {split: evaluate_split(model, context, resources.items[split],
                                                     resources.assets, resources.palm_ids, split=split)
                               for split in DEV}
                    proof = dev_score(reports, guard_protocol)
                    _write_json(out_dir / f"development_{step}.json", reports)
                    _write_json(out_dir / f"guard_{step}.json", proof)
                    rank = tuple(proof["rank"])
                    selected_now, best_rank, best_step, decision = checkpoint_selection(
                        step, proof, best_rank, best_step, short=short)
                    checkpoint_decisions.append(decision)
                    _write_json(out_dir / f"selection_step_{step}.json", decision)
                    history.append({
                        "step": step, "rank": proof["rank"], "passed": proof["passed"],
                        "checks": proof["checks"], "hands": proof["hands"],
                        "counts": proof["lower"]["counts"], "selection": decision,
                        "loss": last_step_loss,
                    })
                    payload = _checkpoint_payload(
                        model, optimizer, sampler, rng, aug, noise, step,
                        protocol_sha256=protocol_sha, protocol_path=protocol_meta and protocol_meta["path"],
                        initializer=initializer_identity, data_identity=data_identity,
                        config_meta=config_info["meta"], source_identity=_source_files(),
                        samples=samples, rank=list(rank), passed=proof["passed"],
                        selected_step=best_step, selection=decision,
                        initializer_identity=initializer_identity)
                    _save_torch(out_dir / "checkpoints" / f"step_{step:04d}.pt", payload)
                    _save_torch(out_dir / "last.pt", payload)
                    if selected_now:
                        _save_torch(out_dir / "best.pt", payload)
                    _write_json(out_dir / "history.json", history)
                    print("REGRESSION_DEV", step, "passed", proof["passed"], "rank", proof["rank"],
                          "selected", selected_now, flush=True)
        progress.close()
    finally:
        if not progress.closed:
            progress.close()
    # Ensure final checkpoint is persisted even if target is not a development node.
    if (out_dir / "last.pt").is_file():
        last_payload = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        last_step = int(last_payload.get("step", -1))
    else:
        last_step = -1
    if completed != last_step:
        saved_sampler = RegressionSampler(resources)
        payload = _checkpoint_payload(
            model, optimizer, saved_sampler, rng, aug, noise, completed,
            protocol_sha256=protocol_sha, protocol_path=protocol_meta and protocol_meta["path"],
            initializer=initializer_identity, data_identity=data_identity,
            config_meta=config_info["meta"], source_identity=_source_files(),
            samples=samples, rank=list(best_rank) if best_rank is not None else None,
            passed=False, selected_step=best_step, selection=None,
            initializer_identity=initializer_identity)
        _save_torch(out_dir / "last.pt", payload)
    seconds = perf_counter() - begin
    final_state = _clone_state(model.state_dict())
    final_hash = _state_sha(final_state)
    changed_trainable = [name for name, value in model.named_parameters()
                         if name in initial_trainable and not torch.equal(value, initial_trainable[name])]
    changed_frozen = [name for name, value in model.named_parameters()
                      if name in initial_frozen and not torch.equal(value, initial_frozen[name])]
    parameter_change_norm = _update_norm(model, initial_trainable)
    if changed_frozen:
        raise ValueError(f"Frozen Regression parameters changed: {changed_frozen[:4]}")
    final_guard = None
    if checkpoint_decisions:
        final_guard = next((entry for entry in reversed(history)
                            if entry["step"] == completed), None)
    selected = best_step if best_step is not None and (out_dir / "best.pt").is_file() else None
    status = selection_status(short, selected)
    if short and completed == target:
        restored = TrainableUpperPose.from_regression_checkpoint(
            resources.body, torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False), trainable=False)
        restored.eval()
        reload_reports = {split: evaluate_split(restored, context, resources.items[split],
                                                resources.assets, resources.palm_ids, split=split)
                          for split in DEV}
        reload_ok = reload_reports == {split: read(out_dir / f"development_{completed}.json")[split] for split in DEV}
        after_invariant = _invariant(resources, restored)
        gradient_paths = all(any(record["gradients"][name] > 0.0 for record in gradient_records)
                            for name in ("regressors.", "states."))
        short_checks = {
            "reload": bool(reload_ok),
            "step": int(torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)["step"]) == target,
            "gradient": bool(gradient_paths),
            "invariant": bool(initial_invariant["preserved"] and after_invariant["preserved"]),
            "frozen_unchanged": not changed_frozen,
            "parameters_updated": bool(changed_trainable),
        }
        short_passed = all(short_checks.values())
        short_receipt = {
            "variant": "regress", "completed": completed, "target": target, "seconds": seconds,
            "samples": dict(samples), "last": {"path": str(out_dir / "last.pt"),
                                               "sha256": sha256((out_dir / "last.pt").read_bytes()).hexdigest()},
            "selected": {"path": str(out_dir / "best.pt"),
                         "sha256": sha256((out_dir / "best.pt").read_bytes()).hexdigest()} if (out_dir / "best.pt").is_file() else None,
            "passed": short_passed, "checks": short_checks,
            "initial": initial_invariant, "after": after_invariant,
            "gradients": gradient_records,
        }
        _write_json(out_dir / "receipt.json", short_receipt)
    summary = {
        "schema": "course81_regression_training_summary_v1",
        "status": status,
        "mode": "short" if short else "formal",
        "variant": "regress",
        "steps": target, "start_step": start_step, "executed_optimizer_steps": max(0, completed - start_step + 1),
        "completed_step": completed,
        "seconds": seconds,
        "best_step": selected,
        "best_selected_step": best_step,
        "best_rank": list(best_rank) if best_rank is not None else None,
        "selected": selected,
        "selection_decisions": checkpoint_decisions,
        "initializer": initializer_identity,
        "protocol": protocol_meta, "protocol_sha256": protocol_sha,
        "initial_state_sha256": initial_hash, "final_state_sha256": final_hash,
        "initial_parameter_summary": initial_summary,
        "initial_parameter_counts": {
            "trainable": sum(value.numel() for value in initial_trainable.values()),
            "frozen": EXPECTED_FROZEN_PARAMETERS,
            "total": sum(value.numel() for value in initial_trainable.values()) + EXPECTED_FROZEN_PARAMETERS,
        },
        "changed_parameter_count": len(changed_trainable),
        "changed_parameters": changed_trainable,
        "parameter_change_norm": parameter_change_norm,
        "changed_frozen_parameter_count": len(changed_frozen),
        "frozen_parameters_unchanged": not changed_frozen,
        "data_identity": data_identity,
        "samples": dict(samples),
        "first_step_loss": gradient_records[0]["loss"] if gradient_records else None,
        "last_step_loss": last_step_loss,
        "all_loss_finite": all(record.get("finite") for record in gradient_records),
        "all_gradients_finite": all(record.get("finite") for record in gradient_records),
        "gradient_records_count": len(gradient_records),
        "checkpoint_sha256": {
            "best": sha256((out_dir / "best.pt").read_bytes()).hexdigest() if (out_dir / "best.pt").is_file() else None,
            "last": sha256((out_dir / "last.pt").read_bytes()).hexdigest() if (out_dir / "last.pt").is_file() else None,
        },
        "output_dir": str(out_dir),
        "final_guard": final_guard,
        "source_identity": _source_files(),
    }
    _write_json(out_dir / "training_summary.json", summary)
    print(json.dumps({key: summary[key] for key in
                      ("status", "mode", "steps", "executed_optimizer_steps", "best_step",
                       "parameter_change_norm", "changed_parameter_count", "checkpoint_sha256")},
                     ensure_ascii=False), flush=True)
    if not short and selected is None:
        print("NO_ELIGIBLE_CHECKPOINT", flush=True)
        return summary
    return summary


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--fit", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--stage1-root", type=Path)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--initializer", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--smplx", type=Path)
    parser.add_argument("--palm-regions", type=Path)
    args = parser.parse_args(argv)
    if args.fit:
        missing = [name for name, value in (
            ("--data-root", args.data_root), ("--manifest", args.manifest),
            ("--stage1-root", args.stage1_root), ("--evidence-root", args.evidence_root),
            ("--initializer", args.initializer), ("--out-dir", args.out_dir))
            if value is None]
        if missing:
            parser.error("--fit requires " + ", ".join(missing))
        if args.threads is not None and args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads or 4)
        torch.set_num_interop_threads(1)
        try:
            result = fit(data_root=args.data_root, manifest=args.manifest,
                         stage1_root=args.stage1_root, evidence_root=args.evidence_root,
                         initializer=args.initializer, out_dir=args.out_dir, steps=args.steps,
                         resume=args.resume, checkpoint=args.checkpoint, config_path=args.config,
                         threads=args.threads, protocol_path=args.protocol,
                         smplx_path=args.smplx, palm_regions_path=args.palm_regions)
        except PermissionError as exc:
            print(json.dumps({"status": "denied", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 2
        return 0 if result.get("status") != "NO_ELIGIBLE_CHECKPOINT" else 2
    torch.set_num_threads(4)
    if args.inspect:
        result = inspect()
    elif args.dry_run:
        result = dry_run()
    else:
        result = evaluate(checkpoint=args.checkpoint)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
