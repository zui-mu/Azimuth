"""Course Local Correction training, constants fitting and checkpoint recovery."""

from __future__ import annotations

from argparse import ArgumentParser
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from training.training_budget import attempt, preflight
import torch

from training.checkpoints import load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.datasets.local_correction_dataset import (
    batch_with_targets,
    data_summary,
    dataset_stats,
    fit_constants,
    hand_pairs,
    load_rows,
    physical_pairs,
    receipts,
    reference_geometry,
    sample_batch_indices,
    validate_split_identity,
    verification_rows,
)
from training.losses.local_correction_loss import supervision
from training.models.local_correction import CAP, ResidualModel, source_geometry
from azimuth.core.assets import asset_path
from azimuth.prediction.unified._core.local_calibration import (
    HIDDEN_WIDTHS,
    INPUT_SIZE,
    OUTPUT_DIM,
    constants_equivalent,
    validate_local_checkpoint,
)

COURSE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = COURSE_ROOT / "configs" / "training" / "local_correction.yaml"
FEATURE_SCHEMA_PATH = COURSE_ROOT / "configs" / "training" / "local_feature_schema.json"
LOCAL_CONSUMED = (
    "seed", "gradient_clip", "loss_terms", "steps", "short_steps", "batch_size",
    "learning_rate", "weight_decay", "validate_every", "threads", "device",
)
LOCAL_METADATA = (
    "schema", "status", "model_class", "input_size", "hidden_widths",
    "output_dim", "bounded_caps", "candidate_modes", "selected_weights",
    "data", "selection",
)
LOCAL_LOSS_KEYS = ("foot_m", "hand_m", "palm_normal", "pelvis_z_m",
                   "foot_pair_vertical", "hand_pairs")
SOURCE_FILES = (
    "configs/training/local_correction.yaml",
    "configs/training/local_feature_schema.json",
    "training/train_local.py",
    "training/datasets/local_correction_dataset.py",
    "training/losses/local_correction_loss.py",
    "training/models/local_correction.py",
    "src/azimuth/prediction/unified/_core/local_calibration.py",
)
EXPECTED_LOSS = {
    "foot_m": 1.0, "hand_m": 1.0, "palm_normal": 0.35, "pelvis_z_m": 0.65,
    "foot_pair_vertical": 0.45, "hand_pairs": 0.25,
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write_json_new(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _config(config_path=None):
    path = Path(config_path or CONFIG_PATH)
    config, meta = load_training_config(path)
    fields = validate_fields(config, consumed=LOCAL_CONSUMED, metadata=LOCAL_METADATA,
                             required=LOCAL_CONSUMED)
    if config["schema"] != "local_correction_v1" or config["model_class"] != "ResidualModel":
        raise ValueError("Local Correction config identity differs")
    if config["input_size"] != INPUT_SIZE or list(config["hidden_widths"]) != list(HIDDEN_WIDTHS) \
            or config["output_dim"] != OUTPUT_DIM:
        raise ValueError("Local Correction network dimensions differ from shared ResidualModel")
    if config["bounded_caps"] != CAP:
        raise ValueError("Local Correction bounded caps differ from shared ResidualModel")
    if config["seed"] != 37 or type(config["seed"]) is not int:
        raise ValueError("Local Correction seed must be 37")
    if config["steps"] != 600 or config["short_steps"] != 12 or config["batch_size"] != 16:
        raise ValueError("Local Correction training budget/batch size differs from frozen protocol")
    if (abs(float(config["learning_rate"]) - 0.0015) > 1e-12
            or abs(float(config["weight_decay"]) - 0.0001) > 1e-12
            or abs(float(config["gradient_clip"]) - 4.0) > 1e-12):
        raise ValueError("Local Correction optimizer hyperparameters differ from frozen protocol")
    if config["validate_every"] != 60 or config["threads"] != 2 or config["device"] != "cpu":
        raise ValueError("Local Correction validation interval/threads/device differ from frozen protocol")
    if (not isinstance(config["loss_terms"], dict)
            or set(config["loss_terms"]) != set(LOCAL_LOSS_KEYS)
            or any(abs(float(config["loss_terms"][key]) - value) > 1e-12
                   for key, value in EXPECTED_LOSS.items())):
        raise ValueError("Local Correction loss terms differ from frozen protocol")
    return config, {"path": str(path.resolve()), "sha256": meta["sha256"],
                    "bytes": meta["bytes"], "meta": meta, **fields}


def _feature_schema_info():
    if not FEATURE_SCHEMA_PATH.is_file():
        raise FileNotFoundError(FEATURE_SCHEMA_PATH)
    schema = _read_json(FEATURE_SCHEMA_PATH)
    if schema.get("input_size") != INPUT_SIZE or schema.get("output_dim") != OUTPUT_DIM:
        raise ValueError("Local feature schema does not match ResidualModel dimensions")
    return schema, {"path": str(FEATURE_SCHEMA_PATH), "sha256": _sha256(FEATURE_SCHEMA_PATH)}


def _source_identity():
    return {f"AzimuthCourse/{rel}": _sha256(COURSE_ROOT / rel) for rel in SOURCE_FILES}


def _asset_constants():
    return _read_json(asset_path("unified.local_constants"))


def _model_from_checkpoint(checkpoint=None):
    expected_constants = _asset_constants()
    path = Path(checkpoint).resolve() if checkpoint is not None else asset_path("unified.local")
    saved, metadata = validate_local_checkpoint(path, expected_constants=expected_constants,
                                                expected_mode="local")
    model = ResidualModel(saved["mode"])
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    identity = dict(metadata)
    if checkpoint is None:
        identity.update(name="local", asset_id="unified.local",
                        bytes=path.stat().st_size)
    return model, saved, identity


def inspect():
    config, config_info = _config()
    saved, identity = load_checkpoint("local")
    model, _, validated = _model_from_checkpoint()
    return {
        "stage": "inspect",
        "checkpoint": validated,
        "config": config_info,
        "mode": saved["mode"],
        "step": saved.get("step"),
        "constants": {
            "coordinate_modes": sorted(saved.get("constants", {}).get("offsets", {})),
            "n_train": saved.get("constants", {}).get("n_train"),
        },
        "model": parameter_summary(model),
        "parameter_state_sha256": state_hash(model.state_dict()),
        "fixture": data_summary(verification_rows(seed=config["seed"])),
        "optimizer_steps": 0,
        "updated": False,
    }


def dry_run():
    config, config_info = _config()
    saved, identity = load_checkpoint("local")
    model, saved, identity = _model_from_checkpoint()
    rows = verification_rows(seed=config["seed"])
    packed = batch_with_targets(rows, saved["constants"], mode="world_constant")
    model.train()
    model.zero_grad(set_to_none=True)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    before_state_hash = state_hash(model.state_dict())
    predictions = model(packed)
    pairs = physical_pairs(rows)
    palm_pairs = hand_pairs(rows)
    loss, parts = supervision(predictions, packed, pairs, palm_pairs, weights=config["loss_terms"])
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"],
                                                   error_if_nonfinite=True)
    gradients = {
        name: {"finite": bool(parameter.grad is not None and torch.isfinite(parameter.grad).all()),
               "norm": float(parameter.grad.norm()) if parameter.grad is not None else None}
        for name, parameter in model.named_parameters()
    }
    unchanged = all(torch.equal(value, before[name]) for name, value in model.named_parameters())
    after_state_hash = state_hash(model.state_dict())
    fidelity = {}
    with torch.inference_mode():
        for key in predictions:
            fidelity[key] = bool(predictions[key].shape == packed["target"][key].shape
                                 and torch.isfinite(predictions[key]).all())
    return {
        "stage": "dry-run",
        "checkpoint": identity,
        "config": config_info,
        "mode": saved["mode"],
        "optimizer_steps": 0,
        "updated": False,
        "parameters_unchanged": unchanged,
        "parameter_state_unchanged": before_state_hash == after_state_hash,
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "gradients": gradients,
        "parts": parts,
        "fixture_rows": len(rows),
        "physical_pairs": len(pairs),
        "hand_pairs": len(palm_pairs),
        "source_feature_shape": list(packed["x"].shape),
        "source_feature_matches_inference": bool(
            torch.equal(packed["x"], torch.stack([
                torch.as_tensor(source_geometry(row)["features"]) for row in rows]))),
        "target_shapes": {key: list(packed["target"][key].shape) for key in predictions},
        "output_shapes": {key: list(value.shape) for key, value in predictions.items()},
        "output_finite": fidelity,
        "shared_model_class": f"{ResidualModel.__module__}.{ResidualModel.__qualname__}",
        "inference_parity": "ResidualModel and source_geometry are imported from course inference",
    }


def evaluate(checkpoint=None):
    config, config_info = _config()
    model, saved, identity = _model_from_checkpoint(checkpoint)
    rows = verification_rows(seed=config["seed"])
    packed = batch_with_targets(rows, saved["constants"], mode="world_constant")
    with torch.inference_mode():
        predictions = model(packed)
        loss, parts = supervision(predictions, packed, weights=config["loss_terms"])
    return {
        "stage": "evaluate",
        "evaluation_scope": "deterministic 8-row verification fixture (not historical validation score)",
        "checkpoint": identity, "config": config_info, "mode": saved["mode"],
        "loss": float(loss.detach()),
        "parts": parts,
        "rows": len(rows),
        "target_finite_rows": int(sum(torch.isfinite(packed["target"]["foot_m"]).all(dim=-1).sum()
                                       for _ in [0])),
        "optimizer_steps": 0,
        "updated": False,
        "historical_validation_rows": 123,
        "historical_selected_step": 540,
    }


def _resolve_train_validation(args):
    root = Path(args.data_root).resolve() if args.data_root else None
    train_path = Path(args.train) if args.train else ((root / "data/train") if root else None)
    validation_path = Path(args.validation) if args.validation else ((root / "data/validation") if root else None)
    if train_path is None or not train_path.exists():
        raise FileNotFoundError("Local training requires --train or --data-root containing data/train")
    if validation_path is None or not validation_path.exists():
        raise FileNotFoundError("Local validation requires --validation or --data-root containing data/validation")
    return root, train_path, validation_path


def _expected_output_root(args):
    if not args.out_dir:
        raise ValueError("Output --out-dir is required")
    out_dir = Path(args.out_dir).resolve()
    boundary = (Path(args.data_root).resolve() if args.data_root
                else COURSE_ROOT.parent.resolve())
    if not out_dir.is_relative_to(boundary):
        raise ValueError(f"Local training output directory must stay inside project root {boundary}: {out_dir}")
    parts = out_dir.parts
    for index in range(len(parts) - 1):
        if parts[index] == "outputs" and parts[index + 1] in ("training", "archive"):
            raise ValueError(f"Local training output cannot write into historical outputs: {out_dir}")
    return out_dir


def fit_constants_entry(args):
    root = Path(args.data_root).resolve() if args.data_root else None
    train_path = Path(args.train) if args.train else ((root / "data/train") if root else None)
    if train_path is None or not train_path.exists():
        raise FileNotFoundError("--fit-constants requires --train or --data-root containing data/train")
    out_dir = _expected_output_root(args)
    if out_dir.exists():
        raise FileExistsError(f"Local constants output directory already exists: {out_dir}")
    started = time.perf_counter()
    rows = load_rows(train_path, data_root=root)
    constants = fit_constants(rows)
    constants["train_receipts"] = receipts(train_path)
    out_dir.mkdir(parents=True, exist_ok=False)
    constants_path = out_dir / "constants.json"
    _write_json_new(constants_path, constants)
    summary = {
        "schema": "course8_local_constants_v1",
        "status": "complete",
        "mode": "local",
        "train_path": str(train_path.resolve()),
        "data_root": str(root) if root else None,
        "n_train": len(rows),
        "train_rows": len(rows),
        "train_receipts_sha256": hashlib.sha256(
            json.dumps(constants["train_receipts"], sort_keys=True).encode("utf-8")).hexdigest(),
        "constants_path": str(constants_path),
        "constants_sha256": _sha256(constants_path),
        "stats": dataset_stats(rows),
        "elapsed_s": time.perf_counter() - started,
        "uses_validation": False,
    }
    _write_json_new(out_dir / "constants_summary.json", summary)
    return summary


def _checkpoint_payload(*, config, config_info, constants, constants_receipt, train_receipts,
                        validation_receipts, code_receipt, source_identity, feature_schema_info,
                        data_identity, seed, step, validation_loss, model_state, optimizer_state,
                        rng_state, torch_rng_state, best_step, best_validation, best_model_state,
                        best_optimizer_state):
    return {
        "schema": "course8_local_checkpoint_v1",
        "mode": "local",
        "input_size": INPUT_SIZE,
        "hidden_widths": list(HIDDEN_WIDTHS),
        "output_dim": OUTPUT_DIM,
        "bounded_caps": dict(CAP),
        "seed": int(seed),
        "step": int(step),
        "validation_loss": float(validation_loss),
        "model_state": {name: value.detach().cpu().clone() for name, value in model_state.items()},
        "optimizer_state": optimizer_state,
        "constants": constants,
        "constants_receipt": constants_receipt,
        "train_receipts": train_receipts,
        "validation_receipts": validation_receipts,
        "code_receipt": code_receipt,
        "source_identity": source_identity,
        "config": config_info,
        "config_sha256": config_info["sha256"],
        "config_values": {key: config[key] for key in LOCAL_CONSUMED},
        "feature_schema_sha256": feature_schema_info["sha256"],
        "data_identity": data_identity,
        "rng_state": rng_state,
        "torch_rng_state": torch_rng_state,
        "best_step": int(best_step),
        "best_validation": float(best_validation),
        "best_model_state": {name: value.detach().cpu().clone() for name, value in best_model_state.items()},
        "best_optimizer_state": best_optimizer_state,
    }


def fit(args):
    if os.environ.get("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING") != "1":
        raise PermissionError(
            "Real Local training requires explicit AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1")
    config, config_info = _config(args.config)
    preflight("local", args.protocol, args.out_dir)
    root, train_path, validation_path = _resolve_train_validation(args)
    out_dir = _expected_output_root(args)
    if out_dir.exists():
        raise FileExistsError(f"Local training output directory already exists: {out_dir}")
    steps = int(args.steps if args.steps is not None else config["steps"])
    validate_every = int(args.validate_every if args.validate_every is not None else config["validate_every"])
    threads = int(args.threads if args.threads is not None else config["threads"])
    device = str(args.device if args.device is not None else config["device"])
    if min(steps, validate_every, threads, config["batch_size"]) < 1 or device != "cpu":
        raise ValueError("Local training steps/validation interval/threads/device invalid")
    seed = int(config["seed"])
    schema, feature_info = _feature_schema_info()
    constants_path = Path(args.constants).resolve() if args.constants else out_dir / "constants.json"
    if not constants_path.is_file():
        raise FileNotFoundError(
            f"Local training constants missing: {constants_path}; run --fit-constants first")
    constants = _read_json(constants_path)
    constants_receipt = {"path": str(constants_path), "sha256": _sha256(constants_path)}
    train_receipts = receipts(train_path)
    if constants.get("train_receipts") != train_receipts:
        raise ValueError("Local constants were not fitted from the exact training roster")
    if constants.get("n_train") != len(train_receipts):
        raise ValueError("Local constants n_train differs from training roster")
    if constants.get("seed") != seed:
        raise ValueError("Local constants seed differs from training config")
    if constants.get("pelvis_fit_banks") != ["bench", "bed"]:
        raise ValueError("Local constants pelvis prior banks differ")
    started = time.perf_counter()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows = load_rows(train_path, data_root=root)
    validation_rows = load_rows(validation_path, data_root=root)
    overlap = validate_split_identity(train_rows, validation_rows)
    validation_receipts = receipts(validation_path)
    network = ResidualModel("local").to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    train_pack = batch_with_targets(train_rows, constants, mode="world_constant", device=device)
    validation_pack = batch_with_targets(validation_rows, constants, mode="world_constant", device=device)
    pairs = physical_pairs(train_rows)
    validation_pairs = physical_pairs(validation_rows)
    palm_pairs = hand_pairs(train_rows)
    validation_palm_pairs = hand_pairs(validation_rows)
    if len(train_rows) == 0 or len(validation_rows) == 0:
        raise ValueError("Local training and validation splits must be nonempty")
    code_path = Path(__file__).resolve()
    code_receipt = {"path": str(code_path), "sha256": _sha256(code_path)}
    source_identity = _source_identity()
    data_identity = {
        "train_path": str(train_path.resolve()), "validation_path": str(validation_path.resolve()),
        "data_root": str(root), "train_rows": len(train_rows), "validation_rows": len(validation_rows),
        "train_receipts_sha256": hashlib.sha256(json.dumps(train_receipts, sort_keys=True).encode()).hexdigest(),
        "validation_receipts_sha256": hashlib.sha256(json.dumps(validation_receipts, sort_keys=True).encode()).hexdigest(),
        "train_receipts_count": len(train_receipts), "validation_receipts_count": len(validation_receipts),
        "split_overlap": overlap,
    }
    initial_state = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
    initial_state_hash = state_hash(network.state_dict())
    initial_parameter_hashes = {
        name: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for name, value in network.named_parameters()
    }
    best = float("inf")
    best_step = 0
    best_state = {name: value.clone() for name, value in network.state_dict().items()}
    best_optimizer_state = copy.deepcopy(optimizer.state_dict())
    start_step = 1
    resume_payload = None
    if args.resume is not None:
        resume_path = Path(args.resume).resolve()
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=True)
        if resume_payload.get("schema") != "course8_local_checkpoint_v1" or resume_payload.get("mode") != "local":
            raise ValueError("Unsupported Local resume checkpoint")
        if not constants_equivalent(resume_payload.get("constants"), constants):
            raise ValueError("Resume Local constants differ from requested constants")
        if resume_payload.get("train_receipts") != train_receipts or \
                resume_payload.get("validation_receipts") != validation_receipts:
            raise ValueError("Resume Local data receipts differ")
        if resume_payload.get("config_sha256") != config_info["sha256"]:
            raise ValueError("Resume Local training config differs")
        network.load_state_dict(resume_payload["model_state"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer_state"])
        torch.set_rng_state(resume_payload["torch_rng_state"])
        rng.bit_generator.state = resume_payload["rng_state"]
        start_step = int(resume_payload["step"]) + 1
        best = float(resume_payload.get("best_validation", best))
        best_step = int(resume_payload.get("best_step", best_step))
        if "best_model_state" in resume_payload:
            best_state = {name: value.clone() for name, value in resume_payload["best_model_state"].items()}
        if "best_optimizer_state" in resume_payload:
            best_optimizer_state = copy.deepcopy(resume_payload["best_optimizer_state"])
        if steps < start_step:
            raise ValueError("Requested Local steps precede the resume checkpoint step")
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "local_feature_schema.json").write_bytes(FEATURE_SCHEMA_PATH.read_bytes())
    progress_path = out_dir / "progress.jsonl"
    validation_nodes = []
    executed = 0
    final_validation = None
    last_components = None

    def pick(data, indices):
        return {key: ({name: part[indices] for name, part in value.items()}
                      if isinstance(value, dict) else value[indices])
                for key, value in data.items()}

    def validate():
        network.eval()
        with torch.inference_mode():
            value, parts = supervision(network(validation_pack), validation_pack,
                                       validation_pairs, validation_palm_pairs,
                                       weights=config["loss_terms"])
        if not bool(torch.isfinite(value)):
            raise RuntimeError("Nonfinite Local validation loss")
        if any(not np.isfinite(float(parts[key])) for key in
               ("foot_m_loss", "hand_m_loss", "palm_normal_loss", "pelvis_z_m_loss",
                "pair_loss", "palm_pair_loss")):
            raise RuntimeError("Nonfinite Local validation component loss")
        if not all(np.isfinite(float(value)) for value in parts.values() if isinstance(value, float)):
            raise RuntimeError("Nonfinite Local validation detail")
        network.train()
        return value, parts

    def save_checkpoint(path, *, step, value, state, is_best, optimizer_state=None):
        payload = _checkpoint_payload(
            config=config, config_info=config_info, constants=constants,
            constants_receipt=constants_receipt, train_receipts=train_receipts,
            validation_receipts=validation_receipts, code_receipt=code_receipt,
            source_identity=source_identity, feature_schema_info=feature_info,
            data_identity=data_identity, seed=seed, step=step, validation_loss=value,
            model_state=state,
            optimizer_state=optimizer_state if optimizer_state is not None else optimizer.state_dict(),
            rng_state=rng.bit_generator.state, torch_rng_state=torch.get_rng_state(),
            best_step=best_step, best_validation=best,
            best_model_state=best_state, best_optimizer_state=best_optimizer_state)
        pending = path.with_suffix(path.suffix + ".pending")
        torch.save(payload, pending)
        pending.replace(path)
        return {"path": str(path), "sha256": _sha256(path), "step": int(step),
                "validation_loss": float(value), "is_best": bool(is_best)}

    phase = "recovery" if args.resume else ("short" if steps <= config["short_steps"] else "formal")
    with attempt("local", args.protocol, out_dir, phase, steps - start_step + 1) as update:
        with progress_path.open("x", encoding="utf-8") as progress:
            for step in range(start_step, steps + 1):
                network.train()
                ids, batch_pairs, batch_palm = sample_batch_indices(
                    rng, len(train_rows), pairs, palm_pairs, config["batch_size"])
                packed = pick(train_pack, ids)
                optimizer.zero_grad(set_to_none=True)
                prediction = network(packed)
                loss, parts = supervision(prediction, packed, batch_pairs, batch_palm,
                                          weights=config["loss_terms"])
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Nonfinite Local training loss at step {step}")
                if not sum(int(parts[key]) for key in ("foot_count", "hand_count", "normal_count", "pelvis_count")):
                    raise RuntimeError(f"No finite supervised Local step at {step}")
                if any(not np.isfinite(float(parts[key])) for key in
                       ("foot_m_loss", "hand_m_loss", "palm_normal_loss", "pelvis_z_m_loss",
                        "pair_loss", "palm_pair_loss")):
                    raise RuntimeError(f"Nonfinite Local component loss at step {step}")
                loss.backward()
                for parameter in network.parameters():
                    if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                        raise RuntimeError(f"Nonfinite Local gradient at step {step}")
                gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                    network.parameters(), float(config["gradient_clip"]), error_if_nonfinite=True))
                if not np.isfinite(gradient_norm):
                    raise RuntimeError(f"Nonfinite Local gradient norm at step {step}")
                update(optimizer)
                if any(not bool(torch.isfinite(parameter).all()) for parameter in network.parameters()):
                    raise RuntimeError(f"Nonfinite Local parameter after step {step}")
                for buffer in network.buffers():
                    if not bool(torch.isfinite(buffer).all()):
                        raise RuntimeError(f"Nonfinite Local buffer after step {step}")
                executed += 1
                record = {
                    "step": step, "loss": float(loss.detach()), "gradient_norm": gradient_norm,
                    "elapsed_s": time.perf_counter() - started, "examples": len(ids), **parts,
                    "sample_indices": list(ids), "batch_pairs": [list(x) for x in batch_pairs],
                    "batch_palm_pairs": [list(x) for x in batch_palm],
                    "optimizer_step_count": executed,
                }
                if args.resume is not None:
                    record["resumed_from"] = str(Path(args.resume).resolve())
                if step == 1 or step == steps or step % validate_every == 0:
                    value, validation_parts = validate()
                    final_validation = float(value)
                    last_components = validation_parts
                    record["validation"] = float(value)
                    record["validation_components"] = validation_parts
                    new_best = float(value) < best
                    if new_best:
                        best = float(value)
                        best_step = step
                        best_state = {name: value_.detach().cpu().clone()
                                      for name, value_ in network.state_dict().items()}
                        best_optimizer_state = copy.deepcopy(optimizer.state_dict())
                    last_info = save_checkpoint(out_dir / "last.pt", step=step, value=float(value),
                                                state=network.state_dict(), is_best=False)
                    if new_best:
                        best_info = save_checkpoint(out_dir / "best.pt", step=best_step, value=best,
                                                    state=best_state, is_best=True,
                                                    optimizer_state=best_optimizer_state)
                    else:
                        best_info = {"path": str(out_dir / "best.pt"),
                                     "sha256": _sha256(out_dir / "best.pt") if (out_dir / "best.pt").is_file() else None,
                                     "step": int(best_step), "validation_loss": float(best), "is_best": True}
                    validation_nodes.append({
                        "step": step, "validation": float(value),
                        "validation_components": validation_parts,
                        "best_step": best_step, "best_validation": best,
                        "last": last_info, "best": best_info,
                    })
                progress.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                progress.flush()
    if final_validation is None:
        final_value, final_components = validate()
        final_validation = float(final_value)
        last_components = final_components
        if final_value < best:
            best = float(final_value)
            best_step = steps
            best_state = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())
        save_checkpoint(out_dir / "last.pt", step=steps, value=float(final_value),
                        state=network.state_dict(), is_best=False)
        save_checkpoint(out_dir / "best.pt", step=best_step, value=best,
                        state=best_state, is_best=True, optimizer_state=best_optimizer_state)
    elif not (out_dir / "best.pt").is_file():
        save_checkpoint(out_dir / "best.pt", step=best_step, value=best,
                        state=best_state, is_best=True, optimizer_state=best_optimizer_state)
    final_state = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
    final_state_hash = state_hash(final_state)
    changed_parameters = []
    parameter_change_sq = 0.0
    for name, value in network.named_parameters():
        digest = hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        if digest != initial_parameter_hashes[name]:
            changed_parameters.append(name)
        delta = value.detach().cpu() - initial_state[name]
        parameter_change_sq += float(delta.square().sum())
    log_rows = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines()]
    summary = {
        "schema": "course8_local_training_run_v1",
        "status": "complete",
        "mode": "local",
        "steps": steps,
        "start_step": start_step,
        "executed_optimizer_steps": executed,
        "optimizer_steps": executed,
        "seed": seed,
        "device": device,
        "threads": threads,
        "validate_every": validate_every,
        "resumed_from": str(Path(args.resume).resolve()) if args.resume is not None else None,
        "best_step": best_step,
        "best_validation": float(best),
        "final_validation": float(final_validation),
        "final_validation_components": last_components,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_pairs": len(pairs),
        "validation_pairs": len(validation_pairs),
        "train_palm_pairs": len(palm_pairs),
        "validation_palm_pairs": len(validation_palm_pairs),
        "constants_receipt": constants_receipt,
        "config": config_info,
        "config_values": {key: config[key] for key in LOCAL_CONSUMED},
        "source_identity": source_identity,
        "feature_schema": feature_info,
        "data_identity": data_identity,
        "code_receipt": code_receipt,
        "initial_parameter_hashes": initial_parameter_hashes,
        "initial_state_sha256": initial_state_hash,
        "final_state_sha256": final_state_hash,
        "changed_parameter_count": len(changed_parameters),
        "changed_parameters": changed_parameters,
        "parameter_change_norm": parameter_change_sq ** 0.5,
        "first_step_loss": float(log_rows[0]["loss"]),
        "last_step_loss": float(log_rows[-1]["loss"]),
        "validation_nodes": validation_nodes,
        "checkpoint_sha256": {"best": _sha256(out_dir / "best.pt"), "last": _sha256(out_dir / "last.pt")},
        "progress_path": str(progress_path),
        "progress_sha256": _sha256(progress_path),
        "feature_schema_copy": str(out_dir / "local_feature_schema.json"),
        "elapsed_s": time.perf_counter() - started,
    }
    _write_json_new(out_dir / "training_summary.json", summary)
    _write_json_new(out_dir / "run.json", {
        "status": "success", "mode": "local", "training_summary": str(out_dir / "training_summary.json"),
        "best_checkpoint": str(out_dir / "best.pt"), "last_checkpoint": str(out_dir / "last.pt"),
        "best_step": best_step, "best_validation": float(best), "steps": steps,
    })
    return summary


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--inspect", action="store_true")
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--fit-constants", action="store_true")
    actions.add_argument("--fit", action="store_true")
    parser.add_argument("--train", type=Path, help="explicit Local training rows directory or file")
    parser.add_argument("--validation", type=Path, help="explicit Local validation rows directory or file")
    parser.add_argument("--data-root", type=Path,
                        help="explicit project/data root resolving calibration receipts")
    parser.add_argument("--config", type=Path, help="Local training YAML config")
    parser.add_argument("--out-dir", "--output", dest="out_dir", type=Path,
                        help="new project-internal output directory")
    parser.add_argument("--constants", type=Path, help="fitted constants JSON for --fit")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--resume", type=Path, help="Course-8 Local checkpoint to resume")
    parser.add_argument("--checkpoint", type=Path, help="candidate Local checkpoint for --evaluate")
    parser.add_argument("--steps", type=int, help="override total training steps")
    parser.add_argument("--validate-every", type=int, help="override validation interval")
    parser.add_argument("--threads", type=int, help="override Local training torch threads")
    parser.add_argument("--device", help="override device (must be cpu)")
    args = parser.parse_args(argv)
    if args.fit:
        if os.environ.get("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING") != "1":
            print("Real Local training requires explicit AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1", flush=True)
            return 2
        if args.train is None and args.data_root is None:
            parser.error("--fit requires --train or --data-root")
        if args.validation is None and args.data_root is None:
            parser.error("--fit requires --validation or --data-root")
        if args.out_dir is None:
            parser.error("--fit requires --out-dir")
        summary = fit(args)
        print(json.dumps({
            "stage": "fit", "status": summary["status"], "mode": summary["mode"],
            "steps": summary["steps"], "start_step": summary["start_step"],
            "optimizer_steps": summary["optimizer_steps"],
            "executed_optimizer_steps": summary["executed_optimizer_steps"],
            "best_step": summary["best_step"], "best_validation": summary["best_validation"],
            "final_validation": summary["final_validation"],
            "changed_parameter_count": summary["changed_parameter_count"],
            "parameter_change_norm": summary["parameter_change_norm"],
            "output": str(args.out_dir),
            "checkpoint_sha256": summary["checkpoint_sha256"],
        }, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.fit_constants:
        if args.train is None and args.data_root is None:
            parser.error("--fit-constants requires --train or --data-root")
        if args.out_dir is None:
            parser.error("--fit-constants requires --out-dir")
        result = fit_constants_entry(args)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    torch.set_num_threads(3)
    if args.inspect:
        result = inspect()
    elif args.dry_run:
        result = dry_run()
    else:
        result = evaluate(args.checkpoint)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
