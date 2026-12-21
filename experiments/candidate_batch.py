"""Isolated process utilities for the bounded historical replay."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import torch

from azimuth.adapters.assets import resolve_project_context, resolve_project_target
from azimuth.pipeline.prediction import checked_json


def arguments(stage):
    parser = argparse.ArgumentParser(description=stage)
    parser.add_argument("project", type=Path)
    parser.add_argument("run_id")
    if stage != "freeze":
        parser.add_argument("plan_hash")
    if stage == "score":
        parser.add_argument("seal_hash")
        parser.add_argument("references_hash")
        parser.add_argument("name", choices=("score1", "score2"))
    args = parser.parse_args()
    ctx = resolve_project_context(args.project)
    path = resolve_project_target(ctx, Path("outputs/local_audit") / args.run_id, label="run")
    if (not path.is_dir() or path.name != args.run_id or not path.name.startswith("architecture-r5a-")
            or not args.run_id.replace("-", "").isalnum()
            or path.parent != ctx.project_root / "outputs/local_audit"):
        raise ValueError("Invalid R5-A run directory")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.directory = path
    return args


def read_doc(args, name, digest):
    path = resolve_project_target(resolve_project_context(args.project), args.directory / name, label="pin")
    return checked_json(path, digest)


def tasks(args):
    plan = read_doc(args, "inputs.json", args.plan_hash)
    entries = plan["tasks"]
    if not entries or len({t["task_id"] for t in entries}) != len(entries):
        raise ValueError("Empty or duplicate task ledger")
    for task in entries:
        if task["run_id"] != args.run_id:
            raise ValueError("Run mismatch")
    return entries


def observe(args, scoring=False):
    """Trace Python opens and module calls in this disposable process, fail closed on forbidden reads."""
    root, directory = args.project.resolve(), args.directory
    reads, calls = Counter(), Counter()
    denied = []
    trace = dict(reads=reads, calls=calls, denied=denied, pid=os.getpid(),
                 threads=[torch.get_num_threads(), torch.get_num_interop_threads()])

    def audit(event, data):
        if event != "open" or not isinstance(data[0], (str, bytes)):
            return
        path = Path(os.fsdecode(data[0])).absolute()
        if not path.is_relative_to(root):
            return
        rel = path.relative_to(root).as_posix()
        if data[2] & (os.O_WRONLY | os.O_RDWR):
            forbidden = not path.is_relative_to(directory) or (scoring and "predictions" in path.parts)
        else:
            reads[rel] += 1
            if scoring:
                forbidden = path.suffix.lower() in {".pt", ".pth", ".onnx"}
            else:
                forbidden = ("references" in path.parts or path.name in {
                    "development.json", "held_out.json", "quality.json", "references.json",
                    "training.json", "decision.json", "outcome.json", "pose.npz", "mesh.npz",
                    "protocol_r5a.json", "authoring_pose.npz"})
        if forbidden:
            denied.append(rel)
            raise PermissionError(rel)

    def count(module, _):
        name = type(module).__name__
        calls[name] += 1
        if scoring and name in {"FullBodyNet", "UpperBodyNet", "ArmPoseFusion"}:
            raise RuntimeError("Prediction network invoked while scoring")

    sys.addaudithook(audit)
    torch.nn.modules.module.register_module_forward_pre_hook(count)
    if scoring:
        def blocked(*unused, **kwargs):
            raise RuntimeError("No torch.load in score process")
        torch.load = blocked
    return trace


def summarize(expected_ids, rows):
    if not expected_ids or len(set(expected_ids)) != len(expected_ids) or not rows.keys() <= set(expected_ids):
        raise ValueError("Invalid denominator")
    return dict(total=len(expected_ids), missing=sorted(set(expected_ids) - rows.keys()),
                success=sum(row["status"] == "success" for row in rows.values()),
                failed=sum(row["status"] != "success" for row in rows.values()))
