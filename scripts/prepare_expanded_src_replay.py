"""Prepare an isolated R3-B replay environment for the new src/azimuth runtime.

Copies only the new runtime package, optional legacy wrapper, the 13 registered
assets and minimal case inputs (cameras.json + referenced RGB images). Copy-only;
never modifies assets or historical sources.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MANIFEST_SHA256 = "d164d6014e46ce1dfcfdd11636fe431ef0f1861f676cb3433f64a97476814aec"
EXPECTED_LOGICAL_IDS = {
    "smplx_neutral_template", "chair_cad", "upper_landmark_weights",
    "pose_mesh_contact_stage4", "upper_encoder", "lower_encoder",
    "expanded_selection_outcome", "expanded_decision", "expanded_weights",
    "expanded_training_manifest", "geometry_decision", "geometry_weights",
    "geometry_training_manifest",
}


def fail(message):
    raise SystemExit(f"SRC_PREPARE_REJECTED: {message}")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_copy(src, dest, expected_sha):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    if sha_file(dest) != expected_sha:
        fail(f"post-copy sha256 mismatch for {dest}")
    return {"source": str(src), "destination": str(dest), "sha256": expected_sha, "bytes": dest.stat().st_size}


def load_runtime_manifest(source_root):
    manifest_path = source_root / "src/azimuth/runtime_assets.json"
    if not manifest_path.is_file():
        fail(f"missing packaged runtime asset manifest: {manifest_path}")
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_MANIFEST_SHA256:
        fail(f"runtime asset manifest identity changed: {digest}")
    manifest = json.loads(raw.decode("utf-8"))
    entries = manifest.get("assets", [])
    if len(entries) != 13 or {e.get("logical_id") for e in entries} != EXPECTED_LOGICAL_IDS:
        fail("runtime asset manifest must declare the 13 expected logical ids")
    return manifest_path, entries


def validate_asset_root(asset_root, entries):
    root = Path(asset_root).resolve()
    if not root.is_dir():
        fail(f"asset root is not a directory: {root}")
    records = {}
    for entry in entries:
        rel = entry["path"]
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            fail(f"invalid registered asset path: {rel}")
        src = (root / rel).resolve()
        if not src.is_relative_to(root):
            fail(f"asset escapes asset root: {rel}")
        if not src.is_file():
            fail(f"missing registered asset: {rel}")
        digest = sha_file(src)
        if digest != entry["expected_sha256"]:
            fail(f"asset sha256 mismatch for {rel}: {digest}")
        records[entry["logical_id"]] = {"logical_id": entry["logical_id"], "path": rel, "source": str(src), "sha256": digest, "bytes": src.stat().st_size}
    return records


def validate_cases(specs):
    cases = {}
    for spec in specs:
        if "=" not in spec:
            fail(f"--case must be LOGICAL_ID=SOURCE_DIR: {spec}")
        logical_id, source = spec.split("=", 1)
        if not logical_id or "/" in logical_id or "\\" in logical_id or ".." in logical_id:
            fail(f"invalid logical case id: {logical_id}")
        if logical_id in cases:
            fail(f"duplicate logical case id: {logical_id}")
        source_dir = Path(source).resolve()
        if not source_dir.is_dir():
            fail(f"case directory missing: {source_dir}")
        cameras_path = source_dir / "cameras.json"
        if not cameras_path.is_file():
            fail(f"cameras.json missing for {logical_id}")
        cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
        if not isinstance(cameras, list) or len(cameras) != 3:
            fail(f"case {logical_id} must contain exactly three cameras")
        ids = [c.get("id") for c in cameras]
        if len(set(ids)) != 3 or any(not isinstance(i, str) or not i for i in ids):
            fail(f"case {logical_id} camera ids must be three unique strings")
        images = []
        allowed = {"cameras.json"}
        for c in cameras:
            rel_img = c.get("image")
            if not isinstance(rel_img, str) or "\\" in rel_img:
                fail(f"invalid image path for {logical_id}: {rel_img!r}")
            img = (source_dir / rel_img).resolve()
            if not img.is_relative_to(source_dir) or not img.is_file() or img.stat().st_size == 0:
                fail(f"image missing or invalid for {logical_id}: {rel_img}")
            allowed.add(Path(rel_img).as_posix())
            images.append({"camera_id": c["id"], "image": Path(rel_img).as_posix(), "source": str(img), "sha256": sha_file(img)})
        all_files = sorted(p.relative_to(source_dir).as_posix() for p in source_dir.rglob("*") if p.is_file())
        forbidden = [p for p in all_files if p.startswith("reference/") or p.endswith(("pose.npz", "mesh.npz")) or "label" in p.lower()]
        if forbidden:
            fail(f"case {logical_id} contains forbidden reference/label files: {forbidden}")
        ignored = [p for p in all_files if p not in allowed]
        cases[logical_id] = {"logical_id": logical_id, "source": str(source_dir), "cameras_sha256": sha_file(cameras_path), "camera_ids": ids, "images": images, "ignored_non_runtime_files": ignored}
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--with-legacy", action="store_true")
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    if run_dir.exists() and any(run_dir.iterdir()):
        fail(f"run directory must be new or empty: {run_dir}")
    source_root = args.source_root.resolve()
    manifest_path, entries = load_runtime_manifest(source_root)
    assets = validate_asset_root(args.asset_root, entries)
    cases = validate_cases(args.case)

    new_sources = {}
    src_root = source_root / "src/azimuth"
    for p in sorted(src_root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix == ".py" or p.name == "runtime_assets.json":
            rel = p.relative_to(source_root).as_posix()
            new_sources[rel] = {"source": str(p), "sha256": sha_file(p), "bytes": p.stat().st_size}
    if "src/azimuth/__init__.py" not in new_sources or "src/azimuth/cli/expanded.py" not in new_sources:
        fail("new src runtime entry files missing from source root")
    legacy_meta = None
    if args.with_legacy:
        legacy_path = source_root / "legacy/expanded/predict.py"
        if not legacy_path.is_file():
            fail("legacy wrapper missing")
        legacy_meta = {"rel": "legacy/expanded/predict.py", "source": str(legacy_path), "sha256": sha_file(legacy_path), "bytes": legacy_path.stat().st_size}

    run_dir.mkdir(parents=True, exist_ok=True)
    copied_sources = {}
    copied_assets = {}
    copied_cases = {}
    for rel, meta in new_sources.items():
        copied_sources[rel] = write_copy(Path(meta["source"]), run_dir / rel, meta["sha256"])
    if legacy_meta:
        copied_sources[legacy_meta["rel"]] = write_copy(Path(legacy_meta["source"]), run_dir / legacy_meta["rel"], legacy_meta["sha256"])
    for logical_id, meta in assets.items():
        dest = run_dir / "assets" / meta["path"]
        copied_assets[logical_id] = {**meta, **write_copy(Path(meta["source"]), dest, meta["sha256"])}
    for logical_id, meta in cases.items():
        dest_dir = run_dir / "inputs" / logical_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        cameras_dest = dest_dir / "cameras.json"
        shutil.copyfile(Path(meta["source"]) / "cameras.json", cameras_dest)
        if sha_file(cameras_dest) != meta["cameras_sha256"]:
            fail(f"post-copy cameras mismatch for {logical_id}")
        images = []
        for image in meta["images"]:
            dest = dest_dir / image["image"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(image["source"]), dest)
            if sha_file(dest) != image["sha256"]:
                fail(f"post-copy image mismatch for {logical_id}: {image['image']}")
            images.append({"camera_id": image["camera_id"], "image": image["image"], "sha256": image["sha256"], "destination": str(dest)})
        copied_cases[logical_id] = {"logical_id": logical_id, "destination": str(dest_dir), "camera_ids": meta["camera_ids"], "cameras_sha256": meta["cameras_sha256"], "images": images, "ignored_non_runtime_files": meta["ignored_non_runtime_files"]}

    receipt = {
        "schema_version": 1, "stage": "R3-B", "utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve()), "source_root": str(source_root), "asset_root": str(args.asset_root.resolve()),
        "manifest_path": str(manifest_path), "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "copy_mode": "copy_only_no_hardlinks",
        "copied_new_src_count": sum(1 for k in copied_sources if k.startswith("src/azimuth/")),
        "copied_legacy_count": 1 if legacy_meta else 0,
        "copied_asset_count": len(copied_assets),
        "copied_case_count": len(copied_cases),
        "sources": copied_sources, "assets": copied_assets, "cases": copied_cases,
    }
    (run_dir / "prepare_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"prepared": True, "run_dir": str(run_dir.resolve()), "new_src": receipt["copied_new_src_count"], "legacy": receipt["copied_legacy_count"], "assets": len(copied_assets), "cases": len(copied_cases)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
