"""Run the frozen expanded inference entry in a separate process and record outputs.

Used for A (normal original entry) and C (minimal isolated environment) runs.
Does not modify the entry source or numeric environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--entry", default="outputs/training/combined_motion_study/predict.py")
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="audit log directory for this run")
    parser.add_argument("--group", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    project_root = args.project_root.resolve()
    entry = args.entry if Path(args.entry).is_absolute() else project_root / args.entry
    if not entry.is_file():
        raise SystemExit(f"entry not found: {entry}")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = out_dir / "stdout.txt"
    stderr_path = out_dir / "stderr.txt"

    env = os.environ.copy()
    pythonpath = [str(project_root / "code")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env["PYTHONUTF8"] = "1"

    command = [sys.executable, "-B", str(entry), "--case", str(args.case.resolve()), "--destination", str(args.destination)]
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    with open(stdout_path, "w", encoding="utf-8") as out_f, open(stderr_path, "w", encoding="utf-8") as err_f:
        proc = subprocess.run(command, cwd=str(project_root), env=env, stdout=out_f, stderr=err_f)
    seconds = time.perf_counter() - t0
    finished_utc = datetime.now(timezone.utc).isoformat()

    outputs = {}
    for name in ("pose.npz", "mesh.npz", "checks.json"):
        p = args.destination / name
        if p.exists():
            outputs[name] = {"path": str(p.resolve()), "sha256": sha256_file(p), "size_bytes": p.stat().st_size}
    checks = None
    checks_path = args.destination / "checks.json"
    if checks_path.exists():
        try:
            checks = json.loads(checks_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            checks = None

    summary = {
        "schema_version": 1,
        "stage": "R3-A",
        "group": args.group,
        "case_id": args.case_id,
        "run_id": args.run_id,
        "mode": "plain_original_entry",
        "project_root": str(project_root),
        "entry": str(entry),
        "case": str(args.case.resolve()),
        "destination": str(args.destination),
        "command": command,
        "cwd": str(project_root),
        "python": sys.executable,
        "pythonpath": env["PYTHONPATH"],
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "seconds": seconds,
        "exit_code": proc.returncode,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stdout_text": stdout_path.read_text(encoding="utf-8", errors="replace"),
        "stderr_text": stderr_path.read_text(encoding="utf-8", errors="replace"),
        "outputs": outputs,
        "checks": checks,
    }
    (out_dir / "run_result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "group": args.group, "case_id": args.case_id, "exit_code": proc.returncode, "seconds": seconds, "outputs": outputs}, ensure_ascii=False))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
