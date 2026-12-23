"""Course-2/8.2 Contact Gate training control, candidate contract and real fit."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

from training.training_budget import attempt, preflight
import torch

from azimuth.contracts import (PROTECTED_SOURCE_DIRS, SEALED_HISTORY_NAMES,
                               project_root, validate_output_path)
from azimuth.prediction.unified._core.mirror_gate import (
    GATE_CANDIDATE_SCHEMA, GATE_EXPECTED_UPSTREAM, GATE_FORMAL_STEPS,
    GATE_MODEL_VERSION, GATE_PARAMETER_COUNT, _state_digest as gate_state_digest,
    validate_gate_checkpoint,
)
from training.checkpoints import TRAINING_CHECKPOINTS, checkpoint_path, load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.datasets.contact_gate_dataset import DATA_PATH, read, tensors, train_anchors, validate
from training.datasets.gate_feature_builder import build_gate_data, compare_gate_data
from training.losses.contact_gate_loss import augmented, contact_gate_loss
from training.models.contact_gate import DistanceGate, FEATURES, ORDER, load_gate

COURSE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = COURSE_ROOT / "configs" / "training" / "contact_gate.yaml"
TRAIN_ENV = "AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING"
GATE_STATE_KEYS = ("anchors_m", "margins_m", "confidence.weight", "confidence.bias", "scale")

CONSUMED_FIELDS = ("features", "order", "seed", "short_steps", "train_steps", "learning_rate",
                   "weight_decay", "label_smoothing", "inactive_weight",
                   "gradient_clip", "augmentation", "gates")
METADATA_FIELDS = ("schema", "status", "train_groups", "dev_groups",
                   "train_families", "dev_families", "active_per_class_train",
                   "active_per_class_dev", "train_rows", "dev_rows",
                   "checkpoint_schema", "device", "torch_threads", "torch_interop_threads",
                   "checkpoint_policy", "short_purpose", "teacher_metric_name")


def _file_sha(path):
    hasher = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def _require_training_authorization():
    if os.environ.get(TRAIN_ENV) != "1":
        raise PermissionError(
            f"Real Contact Gate training requires explicit separate authorization: {TRAIN_ENV}=1")


def _relative_project_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(project_root()).as_posix()
    except ValueError:
        return path.name


def _ensure_project_output_dir(path, *, allow_existing_empty=False):
    path = Path(path)
    root = project_root()
    raw = path.resolve()
    try:
        raw.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Output directory must remain inside the project root: {raw}") from exc
    if any(part in SEALED_HISTORY_NAMES for part in raw.relative_to(root).parts):
        raise ValueError(f"Output directory cannot use sealed history path: {raw}")
    if raw.relative_to(root).parts[0] in PROTECTED_SOURCE_DIRS:
        raise ValueError(f"Output directory cannot be inside course source tree: {raw}")
    parts = raw.relative_to(root).parts
    if parts[:2] in (("outputs", "training"), ("outputs", "archive")):
        raise ValueError(f"Output directory cannot write historical outputs: {raw}")
    if raw.exists():
        if not raw.is_dir():
            raise ValueError(f"Output path is not a directory: {raw}")
        if any(raw.iterdir()):
            raise ValueError(f"Output directory already exists and will not be overwritten: {raw}")
    raw.mkdir(parents=True, exist_ok=True)
    return raw


def _ensure_project_file_output(path):
    path = Path(path).resolve()
    root = project_root()
    relative = path.relative_to(root) if path.is_relative_to(root) else None
    if relative is None:
        raise ValueError(f"Output file must remain inside the project root: {path}")
    if relative.parts and (relative.parts[0] in PROTECTED_SOURCE_DIRS):
        raise ValueError(f"Output file cannot be inside course source tree: {path}")
    if relative.parts[:2] in (("outputs", "training"), ("outputs", "archive")):
        raise ValueError(f"Output file cannot write historical outputs: {path}")
    if any(part in SEALED_HISTORY_NAMES for part in relative.parts):
        raise ValueError(f"Output file cannot write sealed history: {path}")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_and_validate_config(data=None, config_path=CONFIG_PATH):
    config, meta = load_training_config(config_path)
    config_fields = validate_fields(config, consumed=CONSUMED_FIELDS,
                                    metadata=METADATA_FIELDS,
                                    required=("features", "order", "seed", "short_steps", "train_steps",
                                              "learning_rate", "weight_decay", "label_smoothing",
                                              "inactive_weight", "gradient_clip", "augmentation", "gates"))
    if list(config["features"]) != list(FEATURES):
        raise ValueError("Contact Gate config features differ from shared DistanceGate FEATURES")
    if list(config["order"]) != list(ORDER):
        raise ValueError("Contact Gate config order differs from shared DistanceGate ORDER")
    if type(config["seed"]) is not int or type(config["short_steps"]) is not int or type(config["train_steps"]) is not int:
        raise ValueError("Contact Gate seed/short_steps/train_steps must be integers")
    if config["short_steps"] <= 0 or config["train_steps"] <= config["short_steps"]:
        raise ValueError("Contact Gate short_steps must be positive and less than train_steps")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0 or config["gradient_clip"] <= 0:
        raise ValueError("Contact Gate optimizer hyperparameters must be valid")
    if not 0 <= config["label_smoothing"] < 1 or config["inactive_weight"] < 0:
        raise ValueError("Contact Gate loss weights are invalid")
    aug = config["augmentation"]
    if not isinstance(aug, dict) or set(aug) != {"distance_std_m", "confidence_std", "normal_mask_probability"}:
        raise ValueError("Contact Gate augmentation config fields differ")
    if any(not isinstance(value, (int, float)) or value < 0 for value in aug.values()):
        raise ValueError("Contact Gate augmentation values must be non-negative numbers")
    gates = config["gates"]
    if not isinstance(gates, dict) or set(gates) != {"minimum_recall_per_class_of_16",
                                                     "inactive_false_activation_max_of_48"}:
        raise ValueError("Contact Gate gates config fields differ")
    minimum = gates["minimum_recall_per_class_of_16"]
    maximum = gates["inactive_false_activation_max_of_48"]
    if type(minimum) is not int or not 0 <= minimum <= 16 or type(maximum) is not int or not 0 <= maximum <= 48:
        raise ValueError("Contact Gate gates thresholds are invalid")
    if config.get("checkpoint_schema") != GATE_CANDIDATE_SCHEMA:
        raise ValueError("Contact Gate config checkpoint_schema differs")
    if config.get("device") != "cpu":
        raise ValueError("Contact Gate config device must be cpu")
    if (type(config.get("torch_threads")) is not int or config["torch_threads"] <= 0
            or type(config.get("torch_interop_threads")) is not int or config["torch_interop_threads"] <= 0):
        raise ValueError("Contact Gate config thread counts must be positive integers")
    if config.get("checkpoint_policy") != "fixed_240_no_step_selection":
        raise ValueError("Contact Gate config checkpoint policy differs")
    if config.get("short_purpose") != "diagnostic_only":
        raise ValueError("Contact Gate config short purpose differs")
    if data is not None:
        summary = validate(data)
        expected = {
            "train_rows": summary["new_train"]["rows"],
            "dev_rows": summary["new_validation"]["rows"],
            "train_groups": summary["new_train"]["groups"],
            "dev_groups": summary["new_validation"]["groups"],
            "train_families": summary["new_train"]["family_count"],
            "dev_families": summary["new_validation"]["family_count"],
            "active_per_class_train": summary["new_train"]["active_by_class"]["rail"],
            "active_per_class_dev": summary["new_validation"]["active_by_class"]["rail"],
        }
        for key, value in expected.items():
            if key in config and config[key] != value:
                raise ValueError(f"Contact Gate config {key}={config[key]!r} disagrees with data {value}")
    return config, meta, config_fields


class InterceptingOptimizer:
    """Control-flow optimizer that records update calls without changing parameters."""

    def __init__(self, parameters):
        self._parameters = list(parameters)
        self.update_calls = 0
        self.zero_grad_calls = 0

    def zero_grad(self, set_to_none=True):
        self.zero_grad_calls += 1
        for parameter in self._parameters:
            if parameter.grad is not None:
                if set_to_none:
                    parameter.grad = None
                else:
                    parameter.grad.zero_()

    def intercept(self):
        self.update_calls += 1
        return None


def build_model(config, rows_train):
    x, y, active = tensors(rows_train)
    anchors, margins = train_anchors(x, y, active)
    torch.manual_seed(config["seed"])
    net = DistanceGate(anchors, margins)
    return net, anchors, margins, x, y, active


def _gradient_summary(net):
    return {
        name: {"finite": bool(parameter.grad is not None and torch.isfinite(parameter.grad).all()),
               "norm": float(parameter.grad.norm()) if parameter.grad is not None else None}
        for name, parameter in net.named_parameters()
    }


def training_loop(config, rows_train, *, intercept_only=True, optimizer=None,
                  max_steps=None, steps=None):
    """Full training control: forward, loss, backward, clip, update, checkpoint hooks."""
    if intercept_only is not True:
        raise PermissionError("Real updates require run_gate_fit and a frozen budget")
    net, anchors, margins, x, y, active = build_model(config, rows_train)
    if steps is None:
        steps = config["train_steps"] if max_steps is None else max_steps
    optimizer = InterceptingOptimizer(net.parameters())
    generator = torch.Generator().manual_seed(config["seed"] + 11)
    aug = config["augmentation"]
    before = {name: value.detach().clone() for name, value in net.named_parameters()}
    before_buffers = {name: value.detach().clone() for name, value in net.named_buffers()}
    history = []
    net.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = net(augmented(
            x, generator,
            distance_std=aug["distance_std_m"],
            confidence_std=aug["confidence_std"],
            normal_mask_probability=aug["normal_mask_probability"],
        ))
        loss, parts = contact_gate_loss(
            logits, y, active,
            smoothing=config["label_smoothing"],
            inactive_weight=config["inactive_weight"],
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite Contact Gate loss at step {step}")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(
            net.parameters(), config["gradient_clip"], error_if_nonfinite=True))
        optimizer.intercept()
        entry = {
            "step": step, "loss": float(loss.detach()), "gradient_norm": norm,
            "parts": parts, "gradients": _gradient_summary(net),
        }
        history.append(entry)
    unchanged = all(torch.equal(value, before[name]) for name, value in net.named_parameters())
    buffers_unchanged = all(torch.equal(value, before_buffers[name]) for name, value in net.named_buffers())
    return {
        "net": net, "anchors": anchors, "margins": margins, "history": history,
        "optimizer": optimizer, "params_unchanged": unchanged,
        "buffers_unchanged": buffers_unchanged,
        "intercepted_updates": getattr(optimizer, "update_calls", 0) if intercept_only else 0,
        "real_updates_performed": 0 if intercept_only else steps,
    }


def in_memory_serialize_restore(net, config, anchors, margins):
    buffer = io.BytesIO()
    saved = {
        "model": net.state_dict(), "state_order": list(ORDER), "features": list(FEATURES),
        "steps": config["train_steps"],
        "protocol": {"course_config": config, "stage": "in_memory_dry_run"},
    }
    torch.save(saved, buffer)
    buffer.seek(0)
    restored_saved = torch.load(buffer, map_location="cpu", weights_only=True)
    restored = DistanceGate(anchors, margins)
    restored.load_state_dict(restored_saved["model"], strict=True)
    equal = all(torch.equal(restored_saved["model"][name], value)
                for name, value in net.state_dict().items())
    return {
        "schema_order_equal": restored_saved["state_order"] == list(ORDER),
        "schema_features_equal": restored_saved["features"] == list(FEATURES),
        "steps": restored_saved["steps"],
        "state_tensors_equal": bool(equal and len(restored_saved["model"]) == len(net.state_dict())),
    }


def save_checkpoint(path, net, steps, config):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": net.state_dict(), "state_order": list(ORDER), "features": list(FEATURES),
        "steps": steps, "protocol": {"course_config": config},
    }
    with path.open("xb") as stream:
        torch.save(payload, stream)
    return path


def fit_real_training(config_path=CONFIG_PATH, output_path=None):
    """Legacy real-fit entry; requires explicit authorization and an output path."""
    _require_training_authorization()
    if output_path is None:
        raise ValueError("Real Contact Gate training requires an explicit output checkpoint path")
    raise PermissionError("Use run_gate_fit with a frozen authorization and budget")


def evaluate_model(net, rows, *, gates=None):
    x, _, _ = tensors(rows)
    with torch.inference_mode():
        probabilities = net(x).softmax(-1).tolist()
    cases, matrix = {}, {state_name: dict.fromkeys(ORDER, 0) for state_name in ORDER}
    inactive_false = 0
    for row, probability in zip(rows, probabilities, strict=True):
        state = ORDER[max(range(3), key=probability.__getitem__)] if row["valid"] else "free"
        cases.setdefault(row["uid"], {"family": row["family"], "appearance": row["appearance"], "sides": {}})
        cases[row["uid"]]["sides"][row["side"]] = {
            "state": state,
            "probabilities": probability if row["valid"] else [0., 0., 1.],
            "raw_model_probabilities": probability,
            "valid": row["valid"],
        }
        if row["active"]:
            matrix[row["label"]][state] += 1
        else:
            inactive_false += int(state != "free")
    correct = sum(matrix[truth][predicted] for truth in ORDER for predicted in ORDER if truth == predicted)
    active_total = sum(sum(row.values()) for row in matrix.values())
    recall = {state: (matrix[state][state] / sum(matrix[state].values())
                      if sum(matrix[state].values()) else 0.0) for state in ORDER}
    if gates is None:
        minimum, maximum = 15, 0
    else:
        minimum = gates["minimum_recall_per_class_of_16"]
        maximum = gates["inactive_false_activation_max_of_48"]
    passed = (all(matrix[state][state] >= minimum for state in ORDER)
              and inactive_false <= maximum)
    return {
        "state_order": list(ORDER), "features": list(FEATURES), "active_confusion": matrix,
        "active_correct": correct, "active_total": active_total,
        "active_accuracy": correct / active_total if active_total else 0.0,
        "active_accuracy_percent": 100. * correct / active_total if active_total else 0.0,
        "inactive_false_activation": inactive_false, "inactive_false": inactive_false,
        "inactive_total": len(rows) - active_total,
        "recall": recall, "gates_passed": passed, "passed": passed,
        "groups": len(cases),
        "case_groups": {uid: {"family": value["family"],
                              "sides": {side: value["sides"][side]["state"]
                                        for side in ("left", "right")}}
                        for uid, value in sorted(cases.items())},
        "metric_name": "活动手接触意图开发分类准确率",
    }


def evaluate_checkpoint(rows):
    data = read()
    config, meta, config_fields = load_and_validate_config(data)
    saved, identity = load_checkpoint("gate_240")
    net, state = load_gate(identity["path"])
    if saved.get("steps") != config["train_steps"] or state["state_order"] != list(ORDER) or state["features"] != list(FEATURES):
        raise ValueError("Frozen Contact Gate checkpoint schema differs from course config")
    result = evaluate_model(net, rows, gates=config["gates"])
    result.update({
        "checkpoint": identity, "parameter_summary": parameter_summary(net),
        "optimizer_steps": 0, "config": {"meta": meta, **config_fields},
    })
    return result


def inspect():
    data = read()
    config, meta, config_fields = load_and_validate_config(data)
    net, anchors, margins, x, y, active = build_model(config, data["new_train"])
    return {
        "stage": "inspect", "dataset": validate(data), "config": {"meta": meta, **config_fields},
        "features": list(FEATURES), "order": list(ORDER),
        "anchors_m": anchors.tolist(), "margins_m": margins.tolist(),
        "model": parameter_summary(net), "optimizer_steps": 0, "updated": False,
    }


def dry_run():
    data = read()
    config, meta, config_fields = load_and_validate_config(data)
    rows = data["new_train"]
    before_checkpoints = {name: {"path": str(checkpoint_path(name)), "sha256": _file_sha(checkpoint_path(name))}
                          for name in TRAINING_CHECKPOINTS}
    torch.manual_seed(config["seed"])
    before_net, anchors, margins, x, y, active = build_model(config, rows)
    before = {name: value.detach().clone() for name, value in before_net.named_parameters()}
    before_hash = state_hash(before_net.state_dict())
    result = training_loop(config, rows, intercept_only=True, optimizer=None)
    net = result["net"]
    unchanged = all(torch.equal(value, before[name]) for name, value in net.named_parameters())
    state_unchanged = state_hash(net.state_dict()) == before_hash
    last = result["history"][-1]
    first = result["history"][0]
    serialization = in_memory_serialize_restore(net, config, anchors, margins)
    saved, identity = load_checkpoint("gate_240")
    loaded, _ = load_gate(identity["path"])
    after_checkpoints = {name: {"path": str(checkpoint_path(name)), "sha256": _file_sha(checkpoint_path(name))}
                         for name in TRAINING_CHECKPOINTS}
    return {
        "stage": "dry-run", "config": {"meta": meta, **config_fields},
        "dataset": validate(data), "anchors_m": anchors.tolist(), "margins_m": margins.tolist(),
        "optimizer_steps": 0, "real_optimizer_steps": 0, "updated": False,
        "control_loop_steps": len(result["history"]),
        "intercepted_update_calls": result["intercepted_updates"],
        "parameters_unchanged": unchanged, "parameter_state_unchanged": state_unchanged,
        "loss": first["loss"], "last_loss": last["loss"],
        "gradient_norm": first["gradient_norm"], "last_gradient_norm": last["gradient_norm"],
        "gradients": last["gradients"],
        "first_parts": first["parts"], "last_parts": last["parts"],
        "model": parameter_summary(net), "shared_model_class": f"{DistanceGate.__module__}.{DistanceGate.__qualname__}",
        "checkpoint_structure_match": list(net.state_dict().keys()) == list(loaded.state_dict().keys()),
        "checkpoint_parameter_count": parameter_summary(loaded)["parameter_count"],
        "checkpoint_training_steps": saved.get("steps"),
        "in_memory_serialize_restore": serialization,
        "checkpoint_hashes_before": before_checkpoints,
        "checkpoint_hashes_after": after_checkpoints,
        "existing_checkpoints_unchanged": before_checkpoints == after_checkpoints,
        "data_sampling": {
            "train_rows": len(rows), "dev_rows_used_for_training_or_anchors": 0,
            "train_groups": len({row["uid"] for row in rows}),
            "train_families": len({row["family"] for row in rows}),
            "augmentation": config["augmentation"],
            "batch_policy": "full train split each step (matches historical fit)",
        },
        "do_not_claim_convergence": "intercepting optimizer did not update parameters; this is control-flow verification only",
    }


def _data_identity(data, data_path=None):
    content = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    order = [(split, row["uid"], row["side"]) for split in ("new_train", "new_validation") for row in data[split]]
    order_sha = sha256(json.dumps(order, separators=(",", ":")).encode("utf-8")).hexdigest()
    groups = {split: len({row["uid"] for row in data[split]}) for split in ("new_train", "new_validation")}
    return {
        "schema": "course82_gate_data_identity_v1",
        "content_sha256": sha256(content).hexdigest(),
        "file_sha256": _file_sha(data_path) if data_path is not None else None,
        "file_name": Path(data_path).name if data_path is not None else None,
        "counts": {split: len(data[split]) for split in ("new_train", "new_validation")},
        "groups": groups,
        "sample_order_sha256": order_sha,
        "feature_fields": list(FEATURES), "state_order": list(ORDER),
        "side_order": ["left", "right"],
        "allowed_splits": ["new_train", "new_validation"],
    }


def _upstream_identity():
    return {
        "regression_checkpoint_sha256": GATE_EXPECTED_UPSTREAM["regression_checkpoint_sha256"],
        "local_checkpoint_sha256": GATE_EXPECTED_UPSTREAM["local_checkpoint_sha256"],
        "smplx_sha256": GATE_EXPECTED_UPSTREAM["smplx_sha256"],
        "regression_output": "upper.seed_pose",
        "feature_frame": "sagittal_right_hand",
        "regression_asset": "unified.regress900",
        "local_asset": "unified.local",
        "feature_builder": "course82_gate_feature_builder_v1",
    }


def _training_source_files():
    files = []
    for root in (COURSE_ROOT / "training", COURSE_ROOT / "src" / "azimuth"):
        files.extend(sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts))
    for extra in (COURSE_ROOT / "main.py", COURSE_ROOT / "configs" / "training" / "contact_gate.yaml",
                  COURSE_ROOT / "configs" / "training" / "pose_regression.yaml",
                  COURSE_ROOT / "configs" / "unified_manifest.json",
                  COURSE_ROOT / "configs" / "assets_manifest.json"):
        if extra.is_file():
            files.append(extra)
    seen = {}
    for path in files:
        seen[_relative_project_path(path)] = _file_sha(path)
    return dict(sorted(seen.items()))


def _source_tree_sha(files):
    return sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _git_identity():
    worktree = project_root() / ".worktrees" / "azimuth-course"
    if not worktree.is_dir():
        worktree = COURSE_ROOT.parent
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(worktree), *args], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace").stdout.strip()
        except Exception:
            return None
    return {"head": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"),
            "tracked_diff_sha256": sha256(run("diff", "--", "AzimuthCourse", *[str(p.relative_to(worktree)) for p in []]).encode("utf-8")).hexdigest(),
            "tracked_diff_text": run("diff", "--", "AzimuthCourse")}


def _protocol_core(config, config_meta, data, data_path, output_root, threads=3):
    files = _training_source_files()
    git = _git_identity()
    identity = _data_identity(data, data_path)
    return {
        "schema": "course82_gate_training_protocol_v1",
        "status": "FROZEN",
        "created_utc": _utc_now(),
        "git": {"head": git["head"], "branch": git["branch"],
                "tracked_diff_sha256": git["tracked_diff_sha256"]},
        "source_files": files, "source_tree_sha256": _source_tree_sha(files),
        "config": {"path": _relative_project_path(config_meta.get("path", COURSE_ROOT / "configs/training/contact_gate.yaml")),
                   "sha256": config_meta["sha256"], "bytes": config_meta["bytes"]},
        "data_identity": identity,
        "sample_order": [{"split": split, "uid": row["uid"], "side": row["side"],
                          "active": row["active"], "label": row["label"]}
                         for split in ("new_train", "new_validation") for row in data[split]],
        "feature_definition": {"fields": list(FEATURES), "side_order": ["left", "right"],
                               "input_source": "Regression upper.seed_pose after frozen Local evidence",
                               "prohibited_inputs": ["upper.final_pose", "reference pose/mesh", "Gate output probabilities"]},
        "network": {"class": "azimuth.prediction.unified._core.mirror_gate.DistanceGate",
                    "trainable_parameters": 12,
                    "trainable": {"confidence.weight": [2, 4], "confidence.bias": [2], "scale": [2]},
                    "frozen_buffers": {"anchors_m": [2], "margins_m": [2]},
                    "relative_boundary_shift_fraction": 0.04, "free_logit": 0.0, "clamp": [-4.5, 4.5]},
        "initialization": {"method": "anchors/margins from new_train active rows; zero network parameters",
                           "positive_formula": "max(x[active & (y==i), i])",
                           "negative_formula": "min(x[active & (y==i) for y!=i, i])",
                           "dev_rows_for_anchors": 0, "from_gate_240": False},
        "seed": config["seed"], "augmentation_seed": config["seed"] + 11,
        "optimizer": {"name": "AdamW", "learning_rate": config["learning_rate"],
                      "weight_decay": config["weight_decay"], "full_batch": 192},
        "augmentation": dict(config["augmentation"]),
        "loss": {"active": "CrossEntropy(label_smoothing=%s)" % config["label_smoothing"],
                 "inactive_weight": config["inactive_weight"],
                 "label_smoothing": config["label_smoothing"]},
        "schedule": {"short_steps": config["short_steps"], "formal_steps": config["train_steps"],
                     "recovery_steps": 2, "max_real_updates": config["short_steps"] + config["train_steps"] + 2,
                     "formal_starts_from_initial": True, "no_step_selection": True},
        "evaluation": {"metric": "classification and probability quality on new_validation only",
                       "gates": dict(config["gates"])},
        "acceptance": {"minimum_recall_per_class_of_16": config["gates"]["minimum_recall_per_class_of_16"],
                       "inactive_false_activation_max_of_48": config["gates"]["inactive_false_activation_max_of_48"],
                       "real_formal_updates": config["train_steps"], "finite_grad_and_params": True,
                       "reload_consistent": True, "identity_and_protocol_match": True},
        "runtime": {"device": "cpu", "torch_threads": threads,
                    "torch_interop_threads": config.get("torch_interop_threads", 1)},
        "upstream_identity": _upstream_identity(),
        "historical_identity": {
            "gate_240_sha256": "b00ebb5f4af91cb4b42c3b18127a3838fae1f1d77af7b009307dd8064a6158a8",
            "regress900_sha256": GATE_EXPECTED_UPSTREAM["regression_checkpoint_sha256"],
            "local_sha256": GATE_EXPECTED_UPSTREAM["local_checkpoint_sha256"],
        },
        "allowed_inputs": ["new_train", "new_validation"],
        "forbidden_inputs": ["new_test", "blind_plain", "blind_varied", "historical_ai", "old_internal",
                             "old_archive", "old_armchair", "sealed data"],
        "allowed_outputs": _relative_project_path(output_root),
        "frozen_assets_untouched": True,
    }


def freeze_gate_protocol(data_json, out_path, *, config_path=CONFIG_PATH, output_root=None, threads=3):
    data_path = Path(data_json).resolve()
    data = read(data_path)
    config, meta, _ = load_and_validate_config(data, config_path)
    target = _ensure_project_file_output(out_path)
    protocol = _protocol_core(config, meta, data, data_path, output_root or target.parent, threads)
    _write_json(target, protocol)
    return protocol, _file_sha(target)


def _check_protocol(protocol_path, config, config_meta, data_identity, threads=3):
    if protocol_path is None:
        raise ValueError("Real Contact Gate training requires a frozen --protocol path")
    path = Path(protocol_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frozen protocol missing: {path}")
    protocol = json.loads(path.read_text(encoding="utf-8-sig"))
    if protocol.get("status") != "FROZEN" or protocol.get("schema") != "course82_gate_training_protocol_v1":
        raise ValueError("Course-8.2 Gate protocol must be FROZEN with the Course-8.2 schema")
    sources = _training_source_files()
    if protocol.get("source_tree_sha256") != _source_tree_sha(sources):
        raise ValueError("Frozen Course-8.2 protocol source digest differs from current source")
    if protocol["config"]["sha256"] != config_meta["sha256"]:
        raise ValueError("Frozen protocol config sha256 differs")
    if protocol["data_identity"]["content_sha256"] != data_identity["content_sha256"]:
        raise ValueError("Frozen protocol data content sha256 differs")
    if protocol["data_identity"]["sample_order_sha256"] != data_identity["sample_order_sha256"]:
        raise ValueError("Frozen protocol sample order sha256 differs")
    if protocol["seed"] != config["seed"] or protocol["augmentation_seed"] != config["seed"] + 11:
        raise ValueError("Frozen protocol seed differs")
    if protocol["optimizer"]["learning_rate"] != config["learning_rate"] or protocol["optimizer"]["weight_decay"] != config["weight_decay"]:
        raise ValueError("Frozen protocol optimizer differs")
    if protocol["loss"]["inactive_weight"] != config["inactive_weight"] or protocol["loss"]["label_smoothing"] != config["label_smoothing"]:
        raise ValueError("Frozen protocol loss differs")
    if protocol["schedule"]["short_steps"] != config["short_steps"] or protocol["schedule"]["formal_steps"] != config["train_steps"]:
        raise ValueError("Frozen protocol schedule differs")
    schedule = protocol["schedule"]
    if (type(schedule.get("max_real_updates")) is not int
            or schedule["max_real_updates"] != config["short_steps"] + config["train_steps"] + 2
            or schedule.get("recovery_steps") != 2 or protocol["data_identity"] != data_identity
            or protocol.get("allowed_outputs") != _relative_project_path(path.parent)):
        raise ValueError("Gate schedule, authorized root or data identity differs")
    if protocol["augmentation"] != config["augmentation"]:
        raise ValueError("Frozen protocol augmentation differs")
    if protocol["evaluation"]["gates"] != config["gates"]:
        raise ValueError("Frozen protocol gates differ")
    if protocol["runtime"]["torch_threads"] != threads or protocol["runtime"]["torch_interop_threads"] != config.get("torch_interop_threads", 1):
        raise ValueError("Frozen protocol thread count differs")
    if threads != config["torch_threads"]:
        raise ValueError("Requested Gate threads differ from frozen config")
    for key, wanted in _upstream_identity().items():
        if protocol.get("upstream_identity", {}).get(key) != wanted:
            raise ValueError(f"Frozen protocol upstream identity differs: {key}")
    return protocol, _file_sha(path)


def _candidate_payload(net, *, steps, seed, candidate_role, passed, validation_metrics, data_identity,
                       optimizer_state, augmentation_state, config_sha256, protocol_sha256,
                       short_passed=False, extra=None):
    state = {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}
    payload = {
        "schema": GATE_CANDIDATE_SCHEMA,
        "model_version": GATE_MODEL_VERSION,
        "candidate_role": candidate_role,
        "steps": int(steps), "seed": int(seed),
        "state_order": list(ORDER), "features": list(FEATURES),
        "model_state": state,
        "anchors_m": state["anchors_m"].tolist(), "margins_m": state["margins_m"].tolist(),
        "parameter_count": GATE_PARAMETER_COUNT,
        "optimizer_state": optimizer_state,
        "rng_state": {"python": random.getstate(), "torch_seed": int(seed)},
        "torch_rng_state": torch.get_rng_state(),
        "augmentation_state": augmentation_state,
        "data_identity": data_identity,
        "upstream_identity": _upstream_identity(),
        "config_sha256": config_sha256,
        "protocol_sha256": protocol_sha256,
        "model_state_sha256": gate_state_digest(state),
        "validation_metrics": validation_metrics,
        "passed": bool(passed),
        "short_passed": bool(short_passed),
    }
    if extra:
        payload.update(extra)
    return payload


def _save_candidate(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(payload, stream)
    return path


def _write_curves(path, history):
    columns = ["step", "loss", "active_loss", "inactive_loss", "gradient_norm", "param_delta_l2", "param_changed"]
    lines = [",".join(columns)]
    for entry in history:
        lines.append(",".join(str(entry.get(col, "")) for col in columns))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _phase_report(net, rows_dev, config, threshold_gates, technical, steps, real_updates, history,
                  before_state, anchors, margins, checkpoint_path, reload_check, phase,
                  resumed_from=None):
    dev = evaluate_model(net.eval(), rows_dev, gates=threshold_gates)
    gradient_norms = [entry["gradient_norm"] for entry in history]
    first_loss = history[0]["loss"] if history else None
    last_loss = history[-1]["loss"] if history else None
    checks = dict(technical)
    checks["reload"] = bool(reload_check)
    checks["updates"] = len(history) == real_updates
    if phase in ("short", "recovery"):
        passed = all(checks.values())
        status = "SHORT_PASS" if passed else "SHORT_FAIL"
    else:
        passed = all(checks.values()) and bool(dev["passed"])
        status = "ACCEPTED" if passed else "NOT_ELIGIBLE"
    return {
        "phase": phase, "status": status, "passed": passed, "steps": steps,
        "real_updates": real_updates, "candidate_role": (
            "formal_accepted" if phase == "formal" and passed else
            "formal_not_eligible" if phase == "formal" else "short_diagnostic"),
        "resumed_from": resumed_from,
        "checks": checks,
        "gradient_min": min(gradient_norms) if gradient_norms else None,
        "gradient_max": max(gradient_norms) if gradient_norms else None,
        "first_loss": first_loss, "last_loss": last_loss,
        "loss_history": history,
        "anchor_distances_m": anchors.tolist(), "full_train_margins_m": margins.tolist(),
        "development": dev,
        "checkpoint": {"path": _relative_project_path(checkpoint_path), "sha256": _file_sha(checkpoint_path)},
        "parameter_change_l2": float(torch.sqrt(sum(((value - before_state[name].detach().cpu()) ** 2).sum()
                                                     for name, value in net.state_dict().items())).item()),
    }


def _verify_short(root, protocol_sha, config_sha, data_identity, rows_dev, config):
    directory = root / "short"
    receipt = directory / "receipt.json"
    checkpoint = directory / "gate.pt"
    if any(p.resolve() != p for p in (receipt, checkpoint)):
        raise ValueError("Redirected short artifacts")
    proof = json.loads(receipt.read_bytes())
    count = config["short_steps"]
    expected = dict(phase="short", status="SHORT_PASS", passed=True, steps=count,
                    real_updates=count, candidate_role="short_diagnostic", resumed_from=None,
                    protocol_sha256=protocol_sha, config_sha256=config_sha,
                    data_identity=data_identity, upstream_identity=_upstream_identity())
    checks = ("actual_updates", "finite_and_positive_gradients", "finite_parameters",
              "frozen_buffers_unchanged", "nonzero_parameter_update", "real_updates_count",
              "reload", "updates")
    if (any(k not in proof or type(proof[k]) is not type(v) or proof[k] != v
            for k, v in expected.items()) or any(proof.get("checks", {}).get(k) is not True for k in checks)
            or proof.get("checkpoint") != {"path": _relative_project_path(checkpoint),
                                           "sha256": _file_sha(checkpoint)}):
        raise ValueError("Short Gate receipt identity or checks differ")
    history = proof.get("loss_history", [])
    if (len(history) != count or any(r.get("step") != i or not math.isfinite(r["loss"])
            or not 0 < r["gradient_norm"] < math.inf for i, r in enumerate(history, 1))):
        raise ValueError("Invalid short history")
    raw = checkpoint.read_bytes()
    if sha256(raw).hexdigest() != proof["checkpoint"]["sha256"]:
        raise ValueError("Short file changed")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    net, _ = validate_gate_checkpoint(payload, expected_protocol=protocol_sha)
    if (payload.get("training_phase") != "short" or payload.get("start_step") != 0
            or any(payload.get(k) != expected[k] for k in ("protocol_sha256", "config_sha256",
                   "data_identity", "upstream_identity", "steps", "candidate_role"))
            or payload["validation_metrics"] != proof.get("development")
            or evaluate_model(net, rows_dev, gates=config["gates"]) != proof["development"]):
        raise ValueError("Short Gate checkpoint and receipt differ")
    return payload


def run_gate_fit(*, data_json, out_dir, protocol_path, config_path=CONFIG_PATH, steps=None,
                 resume_checkpoint=None, threads=3, reference_steps=None, reference_out=None):
    preflight("gate", protocol_path, out_dir)
    if reference_out and Path(reference_out).resolve().parent != Path(out_dir).resolve():
        raise ValueError("Gate reference output must stay inside phase directory")
    data_path = Path(data_json).resolve()
    data = read(data_path)
    config, config_meta, config_fields = load_and_validate_config(data, config_path)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    output_dir = _ensure_project_output_dir(out_dir)
    if (output_dir / "gate.pt").exists():
        raise FileExistsError(output_dir / "gate.pt")
    target_steps = config["train_steps"] if steps is None else int(steps)
    if target_steps <= 0:
        raise ValueError("Gate training steps must be positive")
    data_identity = _data_identity(data, data_path)
    protocol, protocol_sha = _check_protocol(protocol_path, config, config_meta, data_identity, threads)
    config_sha = config_meta["sha256"]
    resume_payload = None
    start_step = 0
    if resume_checkpoint is not None:
        resume_path = Path(resume_checkpoint).resolve()
        if resume_path != output_dir.parent / "short" / "gate.pt":
            raise ValueError("Gate recovery requires this run's short checkpoint")
        resume_payload = _verify_short(output_dir.parent, protocol_sha, config_sha, data_identity,
                                       data["new_validation"], config)
        if target_steps != config["short_steps"] + protocol["schedule"]["recovery_steps"]:
            raise ValueError("Invalid recovery plan")
        start_step = int(resume_payload["steps"])
        if target_steps <= start_step:
            raise ValueError("Resume target steps must exceed checkpoint steps")
        if target_steps > config["train_steps"]:
            raise ValueError("Resume target exceeds formal training steps")
        phase = "formal" if target_steps == config["train_steps"] and start_step == 0 else "recovery"
    else:
        if target_steps == config["train_steps"]:
            _verify_short(output_dir.parent, protocol_sha, config_sha, data_identity,
                          data["new_validation"], config)
            phase = "formal"
        elif target_steps == config["short_steps"]:
            phase = "short"
        else:
            raise ValueError("Fresh Gate training only supports short_steps (12) or train_steps (240)")
    if output_dir != Path(protocol_path).resolve().parent / phase:
        raise ValueError("Gate output must match the frozen protocol root and phase")
    rows_train = data["new_train"]
    rows_dev = data["new_validation"]
    x, y, active = tensors(rows_train)
    anchors, margins = train_anchors(x, y, active)
    torch.manual_seed(config["seed"])
    net = DistanceGate(anchors, margins)
    if resume_payload is not None:
        for key in ("anchors_m", "margins_m"):
            value = resume_payload["model_state"][key]
            if not torch.allclose(value, net.state_dict()[key], atol=0.0, rtol=0.0):
                raise ValueError("Resume Gate checkpoint anchors/margins differ from training data")
        net.load_state_dict(resume_payload["model_state"], strict=True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
        optimizer.load_state_dict(resume_payload["optimizer_state"])
        generator = torch.Generator().manual_seed(config["seed"] + 11)
        generator.set_state(resume_payload["augmentation_state"])
        if resume_payload.get("torch_rng_state") is not None:
            torch.set_rng_state(resume_payload["torch_rng_state"])
        if isinstance(resume_payload.get("rng_state"), dict) and "python" in resume_payload["rng_state"]:
            random.setstate(resume_payload["rng_state"]["python"])
    else:
        optimizer = torch.optim.AdamW(net.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
        generator = torch.Generator().manual_seed(config["seed"] + 11)
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
    before_state = {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}
    before_param_l2 = {name: value.detach().cpu().clone() for name, value in net.named_parameters()}
    before_buffers = {name: value.detach().cpu().clone() for name, value in net.named_buffers()}
    aug = config["augmentation"]
    history = []
    reference_capture = {}
    pid = os.getpid()
    started = _utc_now()
    start_clock = time.perf_counter()
    print("GATE_OPTIMIZER", phase, pid, started, target_steps - start_step, flush=True)
    net.train()
    previous_params = {name: value.detach().cpu().clone() for name, value in net.named_parameters()}
    required = protocol["schedule"]["max_real_updates"] if phase == "short" else None
    with attempt("gate", protocol_path, output_dir, phase, target_steps - start_step, digest=protocol_sha, required=required) as update:
        for step in range(start_step + 1, target_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            logits = net(augmented(
                x, generator,
                distance_std=aug["distance_std_m"],
                confidence_std=aug["confidence_std"],
                normal_mask_probability=aug["normal_mask_probability"],
            ))
            loss, parts = contact_gate_loss(logits, y, active, smoothing=config["label_smoothing"],
                                            inactive_weight=config["inactive_weight"])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite Contact Gate loss at step {step}")
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(
                net.parameters(), config["gradient_clip"], error_if_nonfinite=True))
            update(optimizer)
            param_delta = float(torch.sqrt(sum(((value.detach().cpu() - previous_params[name]) ** 2).sum()
                                               for name, value in net.named_parameters())).item())
            current_params = {name: value.detach().cpu().clone() for name, value in net.named_parameters()}
            changed = any(not torch.equal(value, previous_params[name]) for name, value in current_params.items())
            previous_params = current_params
            entry = {
                "step": step, "loss": float(loss.detach()), "gradient_norm": norm,
                "active_loss": parts["active_loss"], "inactive_loss": parts["inactive_loss"],
                "total_loss": parts["total_loss"], "param_delta_l2": param_delta,
                "param_changed": changed,
                "gradients": _gradient_summary(net),
            }
            history.append(entry)
            if reference_steps and step in reference_steps:
                reference_capture[step] = {
                    "step": step,
                    "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    "optimizer_state": deepcopy(optimizer.state_dict()),
                    "gradient_norm": norm, "loss": float(loss.detach()),
                }
    elapsed_sec = time.perf_counter() - start_clock
    net.eval()
    after_state = {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}
    changed_params = {name: not torch.equal(after_state[name], before_state[name]) for name in before_param_l2}
    frozen_buffers_unchanged = all(torch.equal(value, before_buffers[name]) for name, value in net.named_buffers())
    gradients = [entry["gradient_norm"] for entry in history]
    technical = {
        "actual_updates": any(changed_params.values()),
        "finite_and_positive_gradients": bool(gradients) and all(math.isfinite(g) and g > 0 for g in gradients),
        "finite_parameters": all(bool(torch.isfinite(value).all()) for value in net.state_dict().values()),
        "frozen_buffers_unchanged": frozen_buffers_unchanged,
        "nonzero_parameter_update": any(changed_params.values()),
        "real_updates_count": len(history) == target_steps - start_step,
    }
    dev_metrics = evaluate_model(net, rows_dev, gates=config["gates"])
    passed_formal = (all(technical.values()) and bool(dev_metrics["passed"])
                     and target_steps == config["train_steps"] and start_step == 0)
    if phase == "short":
        candidate_role = "short_diagnostic"
        candidate_passed = False
        short_passed = all(technical.values()) and len(history) == config["short_steps"]
    elif phase == "formal":
        candidate_role = "formal_accepted" if passed_formal else "formal_not_eligible"
        candidate_passed = passed_formal
        short_passed = False
    else:
        candidate_role = "short_diagnostic"
        candidate_passed = False
        short_passed = all(technical.values())
    optimizer_state = deepcopy(optimizer.state_dict())
    payload = _candidate_payload(
        net, steps=target_steps, seed=config["seed"], candidate_role=candidate_role,
        passed=candidate_passed, validation_metrics=dev_metrics, data_identity=data_identity,
        optimizer_state=optimizer_state, augmentation_state=generator.get_state(),
        config_sha256=config_sha, protocol_sha256=protocol_sha, short_passed=short_passed,
        extra={"resumed_from": _relative_project_path(resume_path) if resume_checkpoint is not None else None,
               "training_phase": phase, "start_step": start_step,
               "history_window": {"first_loss": history[0]["loss"] if history else None,
                                  "last_loss": history[-1]["loss"] if history else None,
                                  "gradient_min": min(gradients) if gradients else None,
                                  "gradient_max": max(gradients) if gradients else None}})
    gate_path = _save_candidate(output_dir / "gate.pt", payload)
    last_path = _save_candidate(output_dir / "last.pt", payload)
    raw_loaded = torch.load(gate_path, map_location="cpu", weights_only=True)
    state_equal = all(torch.equal(raw_loaded["model_state"][name], value)
                      for name, value in net.state_dict().items())
    reload_ok = state_equal and raw_loaded["steps"] == target_steps and raw_loaded["model_state_sha256"] == gate_state_digest(net.state_dict())
    if candidate_role in ("formal_accepted", "short_diagnostic"):
        try:
            reloaded, _ = validate_gate_checkpoint(gate_path, expected_protocol=protocol_sha, require_accepted=(candidate_role == "formal_accepted"))
            with torch.inference_mode():
                reload_ok = reload_ok and bool(torch.equal(reloaded(x), net(x)))
        except Exception:
            reload_ok = False
    report = _phase_report(net, rows_dev, config, config["gates"], technical, target_steps,
                           len(history), history, before_state, anchors, margins, gate_path,
                           reload_ok, phase,
                           resumed_from=_relative_project_path(resume_path) if resume_checkpoint else None)
    report.update({
        "pid": pid, "started_utc": started, "finished_utc": _utc_now(),
        "duration_sec": elapsed_sec, "status": (
            "ACCEPTED" if phase == "formal" and passed_formal else
            "NOT_ELIGIBLE" if phase == "formal" else
            ("SHORT_PASS" if report["passed"] else "SHORT_FAIL")),
        "config": {"meta": {**config_meta, "path": _relative_project_path(config_meta.get("path", CONFIG_PATH))},
                   **config_fields},
        "protocol_sha256": protocol_sha, "config_sha256": config_sha,
        "data_identity": data_identity, "upstream_identity": _upstream_identity(),
        "checkpoint_last": {"path": _relative_project_path(last_path), "sha256": _file_sha(last_path)},
        "changed_parameters": changed_params,
        "parameter_count_changed": sum(changed_params.values()),
        "parameter_names": [name for name, _ in net.named_parameters()],
        "frozen_buffers": {name: value.tolist() for name, value in net.named_buffers()},
        "real_updates_this_process": len(history),
        "start_step": start_step, "target_steps": target_steps,
        "authorized_env": TRAIN_ENV,
    })
    _write_json(output_dir / "predictions_dev.json", {"checkpoint": report["checkpoint"], **dev_metrics})
    _write_curves(output_dir / "training_curves.csv", history)
    if reference_steps:
        if reference_out is None:
            reference_out = output_dir / "reference_steps.pt"
        ref_path = Path(reference_out)
        if ref_path.exists():
            raise FileExistsError(ref_path)
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"schema": "course82_reference_steps_v1", "protocol_sha256": protocol_sha,
                    "steps": reference_capture}, ref_path)
    if phase == "formal" and not passed_formal:
        _write_json(output_dir / "not_eligible.json", {
            "status": "NOT_ELIGIBLE", "reason": "formal classification gates or technical checks failed",
            "real_updates": len(history), "development": dev_metrics,
            "candidate_role": candidate_role, "checkpoint": report["checkpoint"],
        })
    _write_json(output_dir / "receipt.json", report)
    print("GATE_FINISHED", phase, report["status"], target_steps, len(history),
          report["checkpoint"]["sha256"], flush=True)
    return report


def write_g0_candidate(*, data_json, out_dir, protocol_path, config_path=CONFIG_PATH, threads=3):
    data_path = Path(data_json).resolve()
    data = read(data_path)
    config, config_meta, config_fields = load_and_validate_config(data, config_path)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    output_dir = _ensure_project_output_dir(out_dir)
    if (output_dir / "gate.pt").exists():
        raise FileExistsError(output_dir / "gate.pt")
    data_identity = _data_identity(data, data_path)
    protocol, protocol_sha = _check_protocol(protocol_path, config, config_meta, data_identity, threads)
    rows_train = data["new_train"]
    x, y, active = tensors(rows_train)
    anchors, margins = train_anchors(x, y, active)
    torch.manual_seed(config["seed"])
    net = DistanceGate(anchors, margins).eval()
    generator = torch.Generator().manual_seed(config["seed"] + 11)
    dev_metrics = evaluate_model(net, data["new_validation"], gates=config["gates"])
    payload = _candidate_payload(
        net, steps=0, seed=config["seed"], candidate_role="initial_diagnostic",
        passed=False, validation_metrics=dev_metrics, data_identity=data_identity,
        optimizer_state={}, augmentation_state=generator.get_state(),
        config_sha256=config_meta["sha256"], protocol_sha256=protocol_sha,
        short_passed=False, extra={"training_phase": "g0", "start_step": 0})
    gate_path = _save_candidate(output_dir / "gate.pt", payload)
    last_path = _save_candidate(output_dir / "last.pt", payload)
    reloaded, metadata = validate_gate_checkpoint(gate_path, expected_protocol=protocol_sha, require_accepted=False)
    with torch.inference_mode():
        reload_ok = bool(torch.equal(reloaded(x), net(x)))
    report = {
        "phase": "g0", "status": "INITIAL_DIAGNOSTIC", "passed": False,
        "candidate_role": "initial_diagnostic", "steps": 0, "real_updates": 0,
        "gradient_min": None, "gradient_max": None, "first_loss": None, "last_loss": None,
        "anchor_distances_m": anchors.tolist(), "full_train_margins_m": margins.tolist(),
        "development": dev_metrics, "reload": reload_ok,
        "checkpoint": {"path": _relative_project_path(gate_path), "sha256": _file_sha(gate_path)},
        "checkpoint_last": {"path": _relative_project_path(last_path), "sha256": _file_sha(last_path)},
        "parameter_count": GATE_PARAMETER_COUNT, "protocol_sha256": protocol_sha,
        "config_sha256": config_meta["sha256"], "data_identity": data_identity,
        "upstream_identity": _upstream_identity(), "checks": {"reload": reload_ok},
        "frozen_buffers": {name: value.tolist() for name, value in net.named_buffers()},
        "model_state_sha256": metadata["model_state_sha256"],
    }
    _write_json(output_dir / "receipt.json", report)
    _write_json(output_dir / "predictions_dev.json", {"checkpoint": report["checkpoint"], **dev_metrics})
    print("GATE_G0_INITIALIZED", report["status"], report["checkpoint"]["sha256"], flush=True)
    return report


def prepare_gate_data(*, data_root, manifest, evidence_root, out_dir, reference_data=None,
                      regression_checkpoint=None, smplx=None, palm_regions=None, threads=3):
    output_dir = _ensure_project_output_dir(out_dir)
    built, identity, _sources = build_gate_data(
        manifest=manifest, data_root=data_root, evidence_root=evidence_root,
        regression_checkpoint=regression_checkpoint, smplx_path=smplx,
        palm_regions_path=palm_regions, threads=threads, verify=True)
    built_path = output_dir / "gate_data.json"
    _write_json(built_path, built)
    registered = read(DATA_PATH)
    path_b_identity = compare_gate_data(built, registered, tolerance=1e-6)
    path_a_identity = None
    path_b_reference = None
    if reference_data is not None:
        reference = read(Path(reference_data).resolve())
        path_a_identity = compare_gate_data(registered, reference, tolerance=1e-6)
        path_b_reference = compare_gate_data(built, reference, tolerance=1e-6)
    validation = validate(built)
    dataset_summary = {
        "schema": "course82_gate_dataset_summary_v1",
        "allowed_splits": ["new_train", "new_validation"],
        "forbidden_splits_never_opened": identity["forbidden_splits_never_opened"],
        "summary": validation, "manifest": identity["manifest"],
        "split_isolation": identity["split_isolation"], "reconstruction": validation,
        "zero_update_generation": True,
    }
    _write_json(output_dir / "dataset_summary.json", dataset_summary)
    feature_identity = {
        "schema": "course82_feature_identity_v1",
        "path_a_registered_fixture_vs_historical": path_a_identity,
        "path_b_reconstructed_vs_registered_fixture": path_b_identity,
        "path_b_reconstructed_vs_historical": path_b_reference,
        "path_a_accepted": bool(path_a_identity and path_a_identity["passed"]),
        "path_b_accepted_vs_historical": bool((path_b_reference or path_b_identity)["passed"]),
        "path_b_accepted": bool(path_b_identity["passed"] and (path_b_reference is None or path_b_reference["passed"])),
        "paths_reported_separately": True,
        "reconstruction_identity": identity,
        "output_file": {"path": _relative_project_path(built_path), "sha256": _file_sha(built_path)},
    }
    _write_json(output_dir / "feature_identity.json", feature_identity)
    reference_rows = None
    if reference_data is not None:
        reference_rows = compare_gate_data(built, read(Path(reference_data).resolve()), tolerance=1e-6)["rows"]
    else:
        reference_rows = path_b_identity["rows"]
    columns = ["split", "uid", "side", "family", "appearance", "camera_ids", "active", "label", "valid",
               "feature_00", "feature_01", "feature_02", "feature_03", "feature_04", "feature_05",
               "reference_max_abs_diff", "metadata_equal"]
    by_key = {(row["uid"], row["side"]): row for row in (read(Path(reference_data).resolve())["new_train"] +
                                                          read(Path(reference_data).resolve())["new_validation"])
              if reference_data is not None}
    ref_diff = {(row["uid"], row["side"]): row for row in reference_rows}
    lines = [",".join(columns)]
    for split in ("new_train", "new_validation"):
        for row in built[split]:
            key = (row["uid"], row["side"])
            diff = ref_diff.get(key, {})
            lines.append(",".join(str(v) for v in [
                split, row["uid"], row["side"], row["family"], row["appearance"], "|".join(row["camera_ids"]),
                row["active"], row["label"], row["valid"], *[format(float(v), ".17g") for v in row["features"]],
                diff.get("max_abs_diff", ""), diff.get("metadata_equal", ""),
            ]))
    (output_dir / "feature_reconstruction.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "status": "prepared", "output_dir": _relative_project_path(output_dir),
        "data_file": {"path": _relative_project_path(built_path), "sha256": _file_sha(built_path)},
        "path_a_accepted": feature_identity["path_a_accepted"],
        "path_b_accepted": feature_identity["path_b_accepted"],
        "path_b_max_abs_error": max(
            (path_b_reference or path_b_identity)["max_abs_error"],
            path_b_identity["max_abs_error"]),
        "dataset": validation, "allowed_splits": ["new_train", "new_validation"],
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--fit", action="store_true", help="real training; requires separate authorization env")
    group.add_argument("--write-g0", action="store_true", help="write the zero-update G0 diagnostic candidate")
    group.add_argument("--prepare-data", action="store_true", help="reconstruct Gate features from allowed new splits")
    group.add_argument("--freeze-protocol", action="store_true", help="write the FROZEN Course-8.2 protocol")
    parser.add_argument("--data-json", type=Path, help="explicit Gate data JSON for real training/G0/protocol")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--reference-data", type=Path)
    parser.add_argument("--regression-checkpoint", type=Path)
    parser.add_argument("--smplx", type=Path)
    parser.add_argument("--palm-regions", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-out", type=Path)
    parser.add_argument("--reference-steps", help="comma-separated formal step snapshots for recovery comparison")
    parser.add_argument("--reference-out", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", type=Path, help="legacy checkpoint path for --fit")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.fit:
        if os.environ.get(TRAIN_ENV) != "1":
            print("Real Contact Gate training requires explicit separate authorization; "
                  "set AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1 for this training process only.", flush=True)
            return 2
        if args.data_json is None or args.out_dir is None or args.protocol is None:
            print("Real Contact Gate training requires --data-json, --out-dir and frozen --protocol.", flush=True)
            return 2
        reference_steps = None
        if args.reference_steps:
            reference_steps = {int(part.strip()) for part in args.reference_steps.split(",") if part.strip()}
        try:
            if args.resume:
                if args.checkpoint is None:
                    raise ValueError("--resume requires --checkpoint")
                result = run_gate_fit(data_json=args.data_json, out_dir=args.out_dir,
                                      protocol_path=args.protocol, steps=args.steps,
                                      resume_checkpoint=args.checkpoint, threads=args.threads,
                                      reference_steps=reference_steps, reference_out=args.reference_out)
            else:
                result = run_gate_fit(data_json=args.data_json, out_dir=args.out_dir,
                                      protocol_path=args.protocol, steps=args.steps,
                                      threads=args.threads, reference_steps=reference_steps,
                                      reference_out=args.reference_out)
        except Exception as exc:
            print(f"Real Contact Gate training failed: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            return 1
        print(json.dumps({"status": result["status"], "phase": result["phase"], "steps": result["steps"],
                          "real_updates_this_process": result["real_updates_this_process"],
                          "passed": result["passed"], "checkpoint": result["checkpoint"],
                          "development": result["development"]}, indent=2, ensure_ascii=False))
        if result["status"] == "NOT_ELIGIBLE":
            return 2
        return 0
    if args.write_g0:
        if args.data_json is None or args.out_dir is None or args.protocol is None:
            print("--write-g0 requires --data-json, --out-dir and --protocol.", flush=True)
            return 2
        try:
            result = write_g0_candidate(data_json=args.data_json, out_dir=args.out_dir,
                                        protocol_path=args.protocol, threads=args.threads)
        except Exception as exc:
            print(f"Gate G0 initialization failed: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            return 1
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.prepare_data:
        missing = [name for name in ("data_root", "manifest", "evidence_root", "out_dir") if getattr(args, name) is None]
        if missing:
            print("--prepare-data requires " + ", ".join("--" + name.replace("_", "-") for name in missing), flush=True)
            return 2
        try:
            result = prepare_gate_data(
                data_root=args.data_root, manifest=args.manifest, evidence_root=args.evidence_root,
                out_dir=args.out_dir, reference_data=args.reference_data,
                regression_checkpoint=args.regression_checkpoint, smplx=args.smplx,
                palm_regions=args.palm_regions, threads=args.threads)
        except Exception as exc:
            print(f"Gate data preparation failed: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            return 1
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.freeze_protocol:
        if args.data_json is None or args.protocol_out is None:
            print("--freeze-protocol requires --data-json and --protocol-out.", flush=True)
            return 2
        try:
            protocol, digest = freeze_gate_protocol(
                args.data_json, args.protocol_out,
                output_root=args.out_dir or args.protocol_out.parent, threads=args.threads)
        except Exception as exc:
            print(f"Gate protocol freeze failed: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            return 1
        print(json.dumps({"status": "FROZEN", "protocol": _relative_project_path(args.protocol_out),
                          "sha256": digest, "data_content_sha256": protocol["data_identity"]["content_sha256"],
                          "source_tree_sha256": protocol["source_tree_sha256"]}, indent=2, ensure_ascii=False))
        return 0
    if args.inspect:
        result = inspect()
    elif args.dry_run:
        result = dry_run()
    else:
        data = read(args.data_json if args.data_json is not None else DATA_PATH)
        validate(data)
        result = evaluate_checkpoint(data["new_validation"])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
