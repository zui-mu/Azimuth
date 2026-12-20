"""Run asset lock helpers for the project-internal unified asset resolver."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_source_identity(source_root):
    source_root = Path(source_root)
    files = []
    h = hashlib.sha256()
    for root_name in ("src/azimuth", "configs/assets"):
        base = source_root / root_name
        if not base.is_dir():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            rel = path.relative_to(source_root).as_posix()
            digest = sha256_file(path)
            files.append({"relative_path": rel, "sha256": digest, "bytes": path.stat().st_size})
            h.update(f"{rel}\0{digest}\n".encode("utf-8"))
    identity = {
        "source_root": str(source_root),
        "source_bundle_sha256": h.hexdigest(),
        "source_file_count": len(files),
        "git": _git_identity(source_root),
    }
    return identity


def _git_identity(source_root):
    def run(*args):
        proc = subprocess.run(
            ["git", "-C", str(source_root), *args],
            capture_output=True, check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout
    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain=v1", "--untracked-files=all")
    diff = run("diff", "--binary", "HEAD")
    return {
        "available": head is not None,
        "head": head.decode("utf-8", errors="replace").strip() if head is not None else None,
        "dirty": bool(status.strip()) if status is not None else None,
        "status_sha256": _sha256_bytes(status) if status is not None else None,
        "diff_sha256": _sha256_bytes(diff) if diff is not None else None,
        "diff_scope": "git diff --binary HEAD (tracked changes); source_bundle_sha256 covers source files",
    }


def collect_input_identity(case_path, case_bundle=None):
    case_path = Path(case_path)
    cameras = case_path / "cameras.json"
    payload = {
        "case_directory": str(case_path),
        "cameras_json_sha256": sha256_file(cameras) if cameras.is_file() else None,
        "bundle_identity_sha256": getattr(case_bundle, "identity_sha256", None),
        "views": [],
    }
    views = getattr(case_bundle, "views", ()) if case_bundle is not None else ()
    for view in views:
        payload["views"].append({
            "camera_id": getattr(view, "camera_id", None),
            "relative_path": getattr(view, "relative_path", None),
            "file_sha256": getattr(view, "file_sha256", None),
            "rgb_sha256": getattr(view, "rgb_sha256", None),
            "width": getattr(view, "width", None),
            "height": getattr(view, "height", None),
        })
    return payload


def collect_output_identity(destination):
    destination = Path(destination)
    out = {}
    for name in ("pose.npz", "mesh.npz", "checks.json"):
        path = destination / name
        out[name] = {
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    return out


def build_run_assets_lock(*, run_id, status, entry, context, manifest_identity, verified_assets,
                          consumed_assets, input_identity, source_identity, compatibility,
                          failures=None, error=None, output_identity=None, run_utc=None,
                          declared_assets=None, verified_bundles=None, consumed_bundles=None,
                          configuration=None):
    return {
        "schema_version": 2,
        "stage": "Asset-2B",
        "run_id": run_id,
        "utc": run_utc or datetime.now(timezone.utc).isoformat(),
        "status": status,
        "entry": entry,
        "project_context": context,
        "configuration": configuration or {},
        "registry": manifest_identity,
        "compatibility": compatibility,
        "algorithm": source_identity,
        "inputs": input_identity,
        "declared_assets": declared_assets or [],
        "verified_assets": verified_assets or [],
        "consumed_assets": consumed_assets or [],
        "verified_bundles": verified_bundles or [],
        "consumed_bundles": consumed_bundles or [],
        "missing_or_invalid": [{"error": error}] if error else [],
        "failures": list(failures or []),
        "outputs": output_identity or {},
    }


def write_run_assets_lock(path, record):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Refusing to overwrite existing run asset lock: {path}")
    if not path.parent.is_dir():
        raise ValueError(f"Run asset lock parent directory is missing: {path.parent}")
    with open(path, "x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return path
