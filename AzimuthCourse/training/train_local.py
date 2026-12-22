"""Course-2 Local Correction: inspect, zero-update dry-run, and shared-structure parity."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from training.checkpoints import load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.datasets.local_correction_dataset import (
    batch_with_targets,
    data_summary,
    hand_pairs,
    physical_pairs,
    reference_geometry,
    verification_rows,
)
from training.losses.local_correction_loss import supervision
from training.models.local_correction import ResidualModel, source_geometry

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "training" / "local_correction.yaml"
LOCAL_CONSUMED = ("seed", "gradient_clip", "loss_terms")
LOCAL_METADATA = ("schema", "status", "model_class", "input_size", "hidden_widths",
                  "output_dim", "bounded_caps", "steps", "short_steps", "batch_size",
                  "learning_rate", "weight_decay", "candidate_modes", "selected_weights",
                  "data", "selection")
LOCAL_LOSS_KEYS = ("foot_m", "hand_m", "palm_normal", "pelvis_z_m",
                   "foot_pair_vertical", "hand_pairs")


def _config():
    config, meta = load_training_config(CONFIG_PATH)
    fields = validate_fields(config, consumed=LOCAL_CONSUMED, metadata=LOCAL_METADATA,
                             required=("seed", "gradient_clip", "loss_terms"))
    if type(config["seed"]) is not int or config["gradient_clip"] <= 0:
        raise ValueError("Local Correction seed/gradient_clip must be valid")
    if not isinstance(config["loss_terms"], dict) or set(config["loss_terms"]) != set(LOCAL_LOSS_KEYS):
        raise ValueError("Local Correction loss_terms fields differ")
    if any(not isinstance(v, (int, float)) or v < 0 for v in config["loss_terms"].values()):
        raise ValueError("Local Correction loss_terms must be non-negative numbers")
    return config, {"meta": meta, **fields}


def _model_from_checkpoint():
    saved, identity = load_checkpoint("local")
    mode = saved.get("mode")
    if mode not in ("world", "local"):
        raise ValueError(f"Unsupported checkpoint mode {mode!r}")
    model = ResidualModel(mode)
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    return model, saved, identity


def inspect():
    config, config_info = _config()
    saved, identity = load_checkpoint("local")
    model, _, _ = _model_from_checkpoint()
    return {
        "stage": "inspect",
        "checkpoint": identity,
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


def evaluate():
    config, config_info = _config()
    model, saved, identity = _model_from_checkpoint()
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


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(3)
    if args.inspect:
        result = inspect()
    elif args.dry_run:
        result = dry_run()
    else:
        result = evaluate()
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
