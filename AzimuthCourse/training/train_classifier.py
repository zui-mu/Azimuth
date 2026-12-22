"""Course-2 Contact Gate: inspect, zero-update dry-run, and independent dev evaluation."""

from __future__ import annotations

from argparse import ArgumentParser
import json

import torch

from training.checkpoints import load_checkpoint, parameter_summary
from training.datasets.contact_gate_dataset import read, tensors, train_anchors, validate
from training.losses.contact_gate_loss import dry_run_step
from training.models.contact_gate import DistanceGate, FEATURES, ORDER, load_gate


def evaluate_checkpoint(rows):
    saved, identity = load_checkpoint("gate_240")
    net, state = load_gate(identity["path"])
    if saved.get("steps") != 240 or state["state_order"] != list(ORDER) or state["features"] != list(FEATURES):
        raise ValueError("Frozen Contact Gate checkpoint schema differs")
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
        "checkpoint": identity,
        "state_order": list(ORDER),
        "features": list(FEATURES),
        "active_confusion": matrix,
        "active_correct": correct,
        "active_total": active_total,
        "active_accuracy": correct / active_total,
        "active_accuracy_percent": 100. * correct / active_total,
        "inactive_false_activation": inactive_false,
        "inactive_total": len(rows) - active_total,
        "parameter_summary": parameter_summary(net),
        "groups": len(cases),
        "case_groups": {uid: {"family": value["family"],
                              "sides": {side: value["sides"][side]["state"]
                                        for side in ("left", "right")}}
                        for uid, value in sorted(cases.items())},
        "metric_name": "活动手接触意图开发分类准确率",
        "optimizer_steps": 0,
    }


def inspect():
    data = read()
    summary = validate(data)
    rows = data["new_train"]
    x, y, active = tensors(rows)
    anchors, margins = train_anchors(x, y, active)
    net = DistanceGate(anchors, margins)
    return {
        "stage": "inspect",
        "dataset": summary,
        "features": list(FEATURES),
        "order": list(ORDER),
        "anchors_m": anchors.tolist(),
        "margins_m": margins.tolist(),
        "model": parameter_summary(net),
        "optimizer_steps": 0,
        "updated": False,
    }


def dry_run():
    data = read()
    validate(data)
    rows = data["new_train"]
    x, y, active = tensors(rows)
    anchors, margins = train_anchors(x, y, active)
    torch.manual_seed(91423)
    net = DistanceGate(anchors, margins)
    result = dry_run_step(net, rows)
    result["anchors_m"] = anchors.tolist()
    result["margins_m"] = margins.tolist()
    result["model"] = parameter_summary(net)
    result["updated"] = False
    # Independent inference-module parity: load the frozen checkpoint and confirm the same network class.
    saved, identity = load_checkpoint("gate_240")
    loaded, _ = load_gate(identity["path"])
    result["checkpoint_structure_match"] = (
        list(net.state_dict().keys()) == list(loaded.state_dict().keys()))
    result["checkpoint_parameter_count"] = parameter_summary(loaded)["parameter_count"]
    result["checkpoint_training_steps"] = saved.get("steps")
    result["shared_model_class"] = f"{DistanceGate.__module__}.{DistanceGate.__qualname__}"
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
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
