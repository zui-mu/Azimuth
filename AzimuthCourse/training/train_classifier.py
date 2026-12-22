"""Course-2 Contact Gate: complete training control and zero-update verification."""

from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import io
import json
import os
from pathlib import Path

import torch

from training.checkpoints import TRAINING_CHECKPOINTS, checkpoint_path, load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.datasets.contact_gate_dataset import read, tensors, train_anchors, validate
from training.losses.contact_gate_loss import augmented, contact_gate_loss
from training.models.contact_gate import DistanceGate, FEATURES, ORDER, load_gate

COURSE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = COURSE_ROOT / "configs" / "training" / "contact_gate.yaml"

CONSUMED_FIELDS = ("features", "order", "seed", "train_steps", "learning_rate",
                   "weight_decay", "label_smoothing", "inactive_weight",
                   "gradient_clip", "augmentation")
METADATA_FIELDS = ("schema", "status", "short_steps", "train_groups", "dev_groups",
                   "train_families", "dev_families", "active_per_class_train",
                   "active_per_class_dev", "train_rows", "dev_rows", "gates",
                   "teacher_metric_name")


def _file_sha(path):
    hasher = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def load_and_validate_config(data=None, config_path=CONFIG_PATH):
    config, meta = load_training_config(config_path)
    config_fields = validate_fields(config, consumed=CONSUMED_FIELDS,
                                    metadata=METADATA_FIELDS,
                                    required=("features", "order", "seed", "train_steps",
                                              "learning_rate", "weight_decay",
                                              "label_smoothing", "inactive_weight",
                                              "gradient_clip", "augmentation"))
    if list(config["features"]) != list(FEATURES):
        raise ValueError("Contact Gate config features differ from shared DistanceGate FEATURES")
    if list(config["order"]) != list(ORDER):
        raise ValueError("Contact Gate config order differs from shared DistanceGate ORDER")
    if type(config["seed"]) is not int or config["train_steps"] <= 0:
        raise ValueError("Contact Gate seed/train_steps must be positive integers")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0 or config["gradient_clip"] <= 0:
        raise ValueError("Contact Gate optimizer hyperparameters must be valid")
    if not 0 <= config["label_smoothing"] < 1 or config["inactive_weight"] < 0:
        raise ValueError("Contact Gate loss weights are invalid")
    aug = config["augmentation"]
    if not isinstance(aug, dict) or set(aug) != {"distance_std_m", "confidence_std", "normal_mask_probability"}:
        raise ValueError("Contact Gate augmentation config fields differ")
    if any(not isinstance(value, (int, float)) or value < 0 for value in aug.values()):
        raise ValueError("Contact Gate augmentation values must be non-negative numbers")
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

    def step(self):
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
                  max_steps=None):
    """Full training control: forward, loss, backward, clip, update, checkpoint hooks."""
    net, anchors, margins, x, y, active = build_model(config, rows_train)
    steps = config["train_steps"] if max_steps is None else max_steps
    if intercept_only:
        optimizer = InterceptingOptimizer(net.parameters())
    elif optimizer is None:
        optimizer = torch.optim.AdamW(net.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(config["seed"] + 11)
    aug = config["augmentation"]
    before = {name: value.detach().clone() for name, value in net.named_parameters()}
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
        # The real update is intentionally isolated to the non-intercept path.
        if intercept_only:
            optimizer.step()
        else:
            optimizer.step()
        entry = {
            "step": step, "loss": float(loss.detach()), "gradient_norm": norm,
            "parts": parts, "gradients": _gradient_summary(net),
        }
        history.append(entry)
    unchanged = all(torch.equal(value, before[name]) for name, value in net.named_parameters())
    return {
        "net": net, "anchors": anchors, "margins": margins, "history": history,
        "optimizer": optimizer, "params_unchanged": unchanged,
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
    """Complete real training entry; requires explicit separate authorization at CLI."""
    data = read()
    config, meta, _ = load_and_validate_config(data, config_path)
    result = training_loop(config, data["new_train"], intercept_only=False)
    if output_path is not None:
        save_checkpoint(output_path, result["net"], config["train_steps"], config)
    return result


def evaluate_model(net, rows):
    x, _, _ = tensors(rows)
    probabilities = net(x).softmax(-1).tolist()
    cases, matrix = {}, {state_name: dict.fromkeys(ORDER, 0) for state_name in ORDER}
    inactive_false = 0
    for row, probability in zip(rows, probabilities, strict=True):
        state = ORDER[max(range(3), key=probability.__getitem__)] if row["valid"] else "free"
        cases.setdefault(row["uid"], {"family": row["family"], "appearance": row["appearance"], "sides": {}})
        cases[row["uid"]]["sides"][row["side"]] = {
            "state": state,
            "probabilities": probability if row["valid"] else [0., 0., 1.],
            "valid": row["valid"],
        }
        if row["active"]:
            matrix[row["label"]][state] += 1
        else:
            inactive_false += int(state != "free")
    correct = sum(matrix[truth][predicted] for truth in ORDER for predicted in ORDER if truth == predicted)
    active_total = sum(sum(row.values()) for row in matrix.values())
    return {
        "state_order": list(ORDER), "features": list(FEATURES), "active_confusion": matrix,
        "active_correct": correct, "active_total": active_total,
        "active_accuracy": correct / active_total,
        "active_accuracy_percent": 100. * correct / active_total,
        "inactive_false_activation": inactive_false,
        "inactive_total": len(rows) - active_total,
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
    result = evaluate_model(net, rows)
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


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--fit", action="store_true", help="real training; requires separate authorization env")
    parser.add_argument("--output", type=Path, help="new checkpoint path for --fit")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    if args.fit:
        if os.environ.get("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING") != "1":
            print("Real Contact Gate training requires explicit separate authorization; "
                  "use --inspect/--dry-run/--evaluate in this round.", flush=True)
            return 2
        result = fit_real_training(output_path=args.output)
        print(json.dumps({"status": "completed", "steps": result["history"][-1]["step"],
                          "final_loss": result["history"][-1]["loss"]}, ensure_ascii=False))
        return 0
    if args.inspect:
        result = inspect()
    elif args.dry_run:
        result = dry_run()
    else:
        data = read()
        validate(data)
        result = evaluate_checkpoint(data["new_validation"])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
