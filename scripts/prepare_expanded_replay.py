"""Prepare a minimal isolated runtime layout for the frozen expanded inference entry.

Explicitly requires a read-only local asset root and a new isolated run directory.
Only copies the pre-registered 49 tracked source files, 13 local assets, and the
minimal allowed case inputs (cameras.json + referenced images). No directory
scanning, no mtime selection, no hardlinks, no writes to source assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET_MANIFEST = ROOT / "configs/architecture/expanded_runtime_assets.json"
DEFAULT_SOURCE_MANIFEST = ROOT / "configs/architecture/expanded_runtime_sources.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(message: str) -> None:
    raise SystemExit(f"PREPARE_REJECTED: {message}")


def git_output(root: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"git {' '.join(args)} failed in source root: {result.stderr.strip()}")
    return result.stdout


def load_manifest(path: Path, kind: str) -> dict:
    if not path.exists():
        fail(f"missing {kind} manifest: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"invalid {kind} manifest JSON: {exc}")
    if kind == "asset" and (not isinstance(data.get("assets"), list) or not data["assets"]):
        fail("asset manifest must contain at least one registered asset")
    if kind == "source" and not isinstance(data.get("sources"), list):
        fail("source manifest must contain sources list")
    return data


def validate_asset_root(asset_root: Path, asset_manifest: dict) -> tuple[dict[str, dict], dict]:
    if not asset_root.exists() or not asset_root.is_dir():
        fail(f"asset root is not a directory: {asset_root}")
    resolved_root = asset_root.resolve()
    records = {}
    for entry in asset_manifest["assets"]:
        rel = entry["path"]
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            fail(f"invalid registered asset path: {rel}")
        path = (asset_root / rel).resolve()
        if not path.is_relative_to(resolved_root):
            fail(f"asset escapes asset root: {rel}")
        if not path.is_file():
            fail(f"missing registered asset: {rel}")
        digest = sha256_file(path)
        if digest != entry["expected_sha256"]:
            fail(f"asset sha256 mismatch for {rel}: {digest} != {entry['expected_sha256']}")
        records[entry["logical_id"]] = {
            "logical_id": entry["logical_id"],
            "path": rel,
            "source": str(path),
            "sha256": digest,
            "size_bytes": path.stat().st_size,
            "role": entry.get("role", ""),
        }
    by_path = {r["path"]: r for r in records.values()}
    # Cross-file identity bindings for the frozen selection chain.
    def digest(rel: str) -> str:
        return by_path[rel]["sha256"]
    outcome = json.loads((asset_root / "outputs/training/combined_motion_study/results/outcome.json").read_text(encoding="utf-8"))
    decision_path = asset_root / "outputs/training/combined_motion_study/results/decision.json"
    if outcome.get("recommended") != "expanded" or outcome.get("selected") != "expanded":
        fail("expanded selection outcome does not select/recommend expanded")
    if outcome.get("decision_sha256") != digest("outputs/training/combined_motion_study/results/decision.json"):
        fail("outcome.decision_sha256 does not match decision.json sha256")
    expanded_meta = json.loads((asset_root / "outputs/training/combined_motion_study/results/expanded/training.json").read_text(encoding="utf-8"))
    if expanded_meta.get("sha256") != digest("outputs/training/combined_motion_study/results/expanded/weights.pt"):
        fail("expanded training.json sha256 does not match expanded weights")

    geometry_decision = json.loads((asset_root / "outputs/training/full_body_geometry_study/results/decision.json").read_text(encoding="utf-8"))
    if geometry_decision.get("selected") != "geometry":
        fail("geometry decision.json does not select geometry model")
    geometry_meta = json.loads((asset_root / "outputs/training/full_body_geometry_study/results/geometry/training.json").read_text(encoding="utf-8"))
    if geometry_meta.get("weights_sha256") != digest("outputs/training/full_body_geometry_study/results/geometry/weights.pt"):
        fail("geometry training.json weights_sha256 does not match geometry weights")
    if geometry_meta.get("encoder_sha256") != digest("outputs/training/arm_observation_refinement_study/upper/weights.pt"):
        fail("geometry encoder_sha256 does not match upper encoder")
    if geometry_meta.get("lower_encoder_sha256") != digest("outputs/training/lower_body_material_contact_study/results/materials/weights.pt"):
        fail("geometry lower_encoder_sha256 does not match lower encoder")
    bindings = {
        "outcome_recommended": outcome["recommended"],
        "outcome_decision_sha256": outcome["decision_sha256"],
        "geometry_selected": geometry_decision["selected"],
        "expanded_weights_sha256": digest("outputs/training/combined_motion_study/results/expanded/weights.pt"),
        "geometry_weights_sha256": digest("outputs/training/full_body_geometry_study/results/geometry/weights.pt"),
        "upper_encoder_sha256": digest("outputs/training/arm_observation_refinement_study/upper/weights.pt"),
        "lower_encoder_sha256": digest("outputs/training/lower_body_material_contact_study/results/materials/weights.pt"),
    }
    return records, bindings


def validate_source_root(source_root: Path, source_manifest: dict) -> tuple[dict[str, dict], dict]:
    if not source_root.exists() or not source_root.is_dir():
        fail(f"source root is not a directory: {source_root}")
    tracked = set(git_output(source_root, "ls-files").splitlines())
    records = {}
    for entry in source_manifest["sources"]:
        rel = entry["path"]
        if rel not in tracked:
            fail(f"runtime source is not Git-tracked in source root: {rel}")
        path = source_root / rel
        if not path.is_file():
            fail(f"missing tracked runtime source in worktree: {rel}")
        data = path.read_bytes()
        digest = sha256_bytes(data)
        lf_digest = sha256_bytes(data.replace(b"\r\n", b"\n"))
        if digest != entry["worktree_sha256"] and lf_digest != entry["lf_sha256"]:
            fail(f"runtime source content mismatch: {rel}")
        head_blob = git_output(source_root, "rev-parse", f"HEAD:{rel}").strip()
        if head_blob != entry["git_blob"]:
            fail(f"runtime source Git blob mismatch: {rel}")
        records[rel] = {
            "path": rel,
            "source": str(path),
            "sha256": digest,
            "lf_sha256": lf_digest,
            "git_blob": head_blob,
            "size_bytes": len(data),
        }
    return records, {"source_count": len(records), "all_git_blobs_verified": True}


def validate_and_collect_cases(case_specs: list[str], allowed_case_ids: set[str] | None = None) -> dict:
    cases = {}
    for spec in case_specs:
        if "=" not in spec:
            fail(f"--case must be LOGICAL_ID=SOURCE_DIR: {spec}")
        logical_id, source = spec.split("=", 1)
        if not logical_id or "/" in logical_id or "\\" in logical_id or logical_id in {"", ".", ".."}:
            fail(f"invalid case logical id: {logical_id}")
        if logical_id in cases:
            fail(f"duplicate case logical id: {logical_id}")
        source_dir = Path(source)
        if not source_dir.is_dir():
            fail(f"case source is not a directory: {source_dir}")
        cameras_path = source_dir / "cameras.json"
        if not cameras_path.is_file():
            fail(f"missing cameras.json in case: {logical_id}")
        try:
            cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            fail(f"invalid cameras.json for {logical_id}: {exc}")
        if not isinstance(cameras, list) or len(cameras) != 3:
            fail(f"case {logical_id} must have exactly three cameras")
        ids = [c.get("id") for c in cameras]
        if len(set(ids)) != 3 or any(not isinstance(i, str) or not i for i in ids):
            fail(f"case {logical_id} camera ids must be three distinct nonempty strings")
        files = []
        referenced = {"cameras.json"}
        images = []
        for c in cameras:
            rel_image = c.get("image")
            if not isinstance(rel_image, str) or "\\" in rel_image:
                fail(f"invalid image path in {logical_id}: {rel_image!r}")
            image_path = (source_dir / rel_image).resolve()
            if not image_path.is_relative_to(source_dir.resolve()):
                fail(f"image path escapes case directory in {logical_id}: {rel_image}")
            if not image_path.is_file():
                fail(f"missing image in {logical_id}: {rel_image}")
            # verify PNG magic/size not necessarily decode; ensure file nonempty
            if image_path.stat().st_size == 0:
                fail(f"empty image in {logical_id}: {rel_image}")
            referenced.add(Path(rel_image).as_posix())
            images.append({
                "camera_id": c["id"],
                "image": Path(rel_image).as_posix(),
                "width": c.get("width"),
                "height": c.get("height"),
                "source": str(image_path),
                "sha256": sha256_file(image_path),
                "bytes": image_path.stat().st_size,
            })
        # only allow cameras.json and referenced images; record ignored other files
        all_files = sorted(p.relative_to(source_dir).as_posix() for p in source_dir.rglob("*") if p.is_file())
        allowed = set(referenced)
        ignored = [p for p in all_files if p not in allowed]
        forbidden = [p for p in all_files if p.startswith("reference/") or p.endswith("pose.npz") or p.endswith("mesh.npz") or "label" in p.lower()]
        if forbidden:
            fail(f"case {logical_id} contains forbidden reference/label files: {forbidden}")
        cases[logical_id] = {
            "logical_id": logical_id,
            "source": str(source_dir.resolve()),
            "cameras_path": str(cameras_path.resolve()),
            "cameras_sha256": sha256_file(cameras_path),
            "camera_ids": ids,
            "images": images,
            "allowed_files": sorted(allowed),
            "ignored_non_runtime_files": ignored,
            "input_identity_sha256": sha256_bytes(json.dumps({"cameras": sha256_file(cameras_path), "images": images}, sort_keys=True).encode()),
        }
    return cases


def write_copy(src: Path, dest: Path, expected_sha: str) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    actual = sha256_file(dest)
    if actual != expected_sha:
        fail(f"post-copy sha256 mismatch for {dest}")
    return {"destination": str(dest), "sha256": actual, "size_bytes": dest.stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--asset-manifest", type=Path, default=DEFAULT_ASSET_MANIFEST)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--case", action="append", default=[], help="LOGICAL_ID=SOURCE_DIR; repeat for multiple cases")
    parser.add_argument("--inventory-out", type=Path, default=None)
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    if run_dir.exists() and any(run_dir.iterdir()):
        fail(f"run directory must be new or empty: {run_dir}")

    asset_manifest = load_manifest(args.asset_manifest, "asset")
    source_manifest = load_manifest(args.source_manifest, "source")
    assets, bindings = validate_asset_root(args.asset_root, asset_manifest)
    sources, source_receipt = validate_source_root(args.source_root, source_manifest)
    cases = validate_and_collect_cases(args.case)

    run_dir.mkdir(parents=True, exist_ok=True)
    copied_sources = {}
    copied_assets = {}
    copied_cases = {}
    try:
        for rel, meta in sources.items():
            copied_sources[rel] = write_copy(Path(meta["source"]), run_dir / rel, meta["sha256"])
        for logical_id, meta in assets.items():
            copied_assets[logical_id] = {
                **meta,
                "destination": str(run_dir / meta["path"]),
                **write_copy(Path(meta["source"]), run_dir / meta["path"], meta["sha256"]),
            }
        for logical_id, meta in cases.items():
            dest_dir = run_dir / "inputs" / logical_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            cameras_dest = dest_dir / "cameras.json"
            cameras_dest.write_bytes(Path(meta["cameras_path"]).read_bytes())
            if sha256_file(cameras_dest) != meta["cameras_sha256"]:
                fail(f"post-copy cameras mismatch for case {logical_id}")
            image_dests = []
            for image in meta["images"]:
                dest = dest_dir / image["image"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(Path(image["source"]).read_bytes())
                if sha256_file(dest) != image["sha256"]:
                    fail(f"post-copy image mismatch for case {logical_id}: {image['image']}")
                image_dests.append({"camera_id": image["camera_id"], "image": image["image"], "sha256": image["sha256"], "destination": str(dest)})
            copied_cases[logical_id] = {
                "logical_id": logical_id,
                "destination": str(dest_dir),
                "cameras_sha256": meta["cameras_sha256"],
                "camera_ids": meta["camera_ids"],
                "images": image_dests,
                "allowed_files": meta["allowed_files"],
                "ignored_non_runtime_files": meta["ignored_non_runtime_files"],
                "input_identity_sha256": meta["input_identity_sha256"],
            }
    except SystemExit:
        raise
    except Exception as exc:
        fail(f"copy failed: {exc}")

    receipt = {
        "schema_version": 1,
        "stage": "R3-A",
        "utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve()),
        "source_root": str(args.source_root.resolve()),
        "asset_root": str(args.asset_root.resolve()),
        "asset_manifest_sha256": sha256_file(args.asset_manifest),
        "source_manifest_sha256": sha256_file(args.source_manifest),
        "copy_mode": "copy_only_no_hardlinks",
        "copied_source_count": len(copied_sources),
        "copied_asset_count": len(copied_assets),
        "copied_case_count": len(copied_cases),
        "source_receipt": source_receipt,
        "asset_bindings": bindings,
        "sources": copied_sources,
        "assets": copied_assets,
        "cases": copied_cases,
        "allowed_runtime_files_summary": {
            "source": sorted(copied_sources),
            "assets": sorted(a["path"] for a in copied_assets.values()),
            "cases": sorted(copied_cases),
        },
    }
    (run_dir / "prepare_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.inventory_out is not None:
        inventory_path = args.inventory_out
        if inventory_path.exists():
            inv = json.loads(inventory_path.read_text(encoding="utf-8"))
            for row in inv.get("assets", []):
                meta = copied_assets.get(row["logical_id"])
                if meta:
                    row["isolated_runtime_env"] = {
                        "present": True,
                        "sha256": meta["sha256"],
                        "path": meta["destination"],
                        "note": "copied by prepare_expanded_replay.py; copy-only",
                    }
            inventory_path.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "prepared": True,
        "run_dir": str(run_dir.resolve()),
        "sources": len(copied_sources),
        "assets": len(copied_assets),
        "cases": len(copied_cases),
        "asset_manifest_sha256": receipt["asset_manifest_sha256"],
        "source_manifest_sha256": receipt["source_manifest_sha256"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
