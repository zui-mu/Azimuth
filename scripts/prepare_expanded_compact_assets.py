"""Build an R3-C compact expanded runtime asset package into a brand-new directory.

Copy-only from explicit read-only source asset root; preserves byte-identical
files and the compact manifest bytes; never deletes or overwrites anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_safety import (  # noqa: E402
    ReplaySafetyError, sha_file, validate_new_output_root, default_protected_roots,
    is_link_like, resolve_active_audit_root, validate_root_separation,
)

OLD_MANIFEST_SHA = "d164d6014e46ce1dfcfdd11636fe431ef0f1861f676cb3433f64a97476814aec"
COMPACT_MANIFEST_SHA = "53fda25c2b6b97cf80bbb2827a7b0dfd13881d3a62c8c0412ea06b7793729241"
COMPACT_PATHS = {
    "human.neutral_template": "human/neutral_template.npz",
    "furniture.chair": "furniture/chair.json",
    "weights.upper_encoder": "weights/upper_encoder.pt",
    "weights.lower_encoder": "weights/lower_encoder.pt",
    "weights.expanded": "weights/expanded.pt",
    "metadata.expanded_outcome": "metadata/expanded_outcome.json",
    "metadata.expanded_decision": "metadata/expanded_decision.json",
    "metadata.expanded_training": "metadata/expanded_training.json",
    "metadata.geometry_decision": "metadata/geometry_decision.json",
    "metadata.geometry_training": "metadata/geometry_training.json",
}


def copy_new(src, dest, expected_sha):
    src, dest = Path(src), Path(dest)
    if dest.exists() or is_link_like(dest):
        raise ReplaySafetyError(f"refusing to overwrite existing output file: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fin, open(dest, "xb") as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)
    actual = sha_file(dest)
    if actual != expected_sha:
        raise ReplaySafetyError(f"post-copy hash mismatch at {dest}: {actual} != {expected_sha}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-asset-root", type=Path, required=True)
    parser.add_argument("--source-asset-manifest", type=Path, default=ROOT / "configs/architecture/expanded_runtime_assets.json")
    parser.add_argument("--compact-manifest", type=Path, default=ROOT / "configs/architecture/expanded_runtime_compact_v1.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--audit-root", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        source_root = args.source_root.resolve()
        source_asset_root = args.source_asset_root.resolve()
        old_manifest_path = args.source_asset_manifest.resolve()
        compact_manifest_path = args.compact_manifest.resolve()
        if sha_file(old_manifest_path) != OLD_MANIFEST_SHA:
            raise ReplaySafetyError("old 13-asset manifest bytes/hash changed; refusing mixed build")
        if sha_file(compact_manifest_path) != COMPACT_MANIFEST_SHA:
            raise ReplaySafetyError("compact manifest bytes/hash changed; refusing mixed build")
        old_doc = json.loads(old_manifest_path.read_text(encoding="utf-8"))
        compact_doc = json.loads(compact_manifest_path.read_text(encoding="utf-8"))
        old_entries = {e["logical_id"]: e for e in old_doc["assets"]}
        if len(old_entries) != 13:
            raise ReplaySafetyError("old manifest must contain 13 assets")
        if (compact_doc.get("schema_version"), compact_doc.get("manifest_id"), compact_doc.get("manifest_version"), compact_doc.get("asset_count")) != (1, "azimuth.expanded.compact", "R3-C-v1", 10):
            raise ReplaySafetyError("compact manifest schema/id/version mismatch")
        compact_entries = compact_doc["assets"]
        if len(compact_entries) != 10 or {e["logical_id"] for e in compact_entries} != set(COMPACT_PATHS):
            raise ReplaySafetyError("compact manifest logical ids/count mismatch")
        obsolete = {"upper_landmark_weights", "pose_mesh_contact_stage4", "geometry_weights"}
        records = []
        for e in compact_entries:
            lid, path, sha, src_old_id = e.get("logical_id"), e.get("path"), e.get("expected_sha256"), e.get("source_asset_logical_id")
            if COMPACT_PATHS.get(lid) != path:
                raise ReplaySafetyError(f"compact path mismatch for {lid}: {path!r}")
            if src_old_id in obsolete:
                raise ReplaySafetyError(f"compact manifest must not include obsolete asset {src_old_id}")
            if src_old_id not in old_entries:
                raise ReplaySafetyError(f"compact provenance source id missing from old manifest: {src_old_id!r}")
            old = old_entries[src_old_id]
            if old["expected_sha256"] != sha:
                raise ReplaySafetyError(f"compact expected sha differs from old manifest for {src_old_id}")
            src = (source_asset_root / old["path"]).resolve()
            if not src.is_relative_to(source_asset_root) or not src.is_file():
                raise ReplaySafetyError(f"source asset missing or escapes root: {old['path']}")
            if sha_file(src) != sha:
                raise ReplaySafetyError(f"source asset hash mismatch: {old['path']}")
            records.append({"logical_id": lid, "compact_path": path, "source_asset_logical_id": src_old_id,
                            "source_relative_path": old["path"], "source": str(src), "sha256": sha,
                            "bytes": src.stat().st_size})
        active = resolve_active_audit_root(args.output_dir, source_root, explicit=args.audit_root)
        protected = list(default_protected_roots(source_root, active)) + [source_asset_root, args.source_asset_root.resolve()]
        output_dir = validate_new_output_root(args.output_dir, source_root, protected_roots=protected,
                                              active_audit_root=args.audit_root, label="compact package output-dir")
        validate_root_separation(output_dir, source_root=source_root, asset_root=source_asset_root,
                                 active_audit_root=active)
        output_dir.mkdir(parents=False, exist_ok=False)
        copied = []
        for rec in records:
            dest = output_dir / rec["compact_path"]
            copy_new(rec["source"], dest, rec["sha256"])
            copied.append({**rec, "destination": str(dest)})
        manifest_copy = output_dir / "manifest.json"
        copy_new(compact_manifest_path, manifest_copy, COMPACT_MANIFEST_SHA)
        receipt = {
            "schema_version": 1, "stage": "R3-C", "utc": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(output_dir), "source_asset_root": str(source_asset_root),
            "source_asset_manifest": str(old_manifest_path), "source_asset_manifest_sha256": OLD_MANIFEST_SHA,
            "compact_manifest": str(compact_manifest_path), "compact_manifest_sha256": COMPACT_MANIFEST_SHA,
            "package_manifest": str(manifest_copy), "package_manifest_sha256": COMPACT_MANIFEST_SHA,
            "asset_count": 10, "obsolete_assets_not_copied": sorted(obsolete),
            "copy_mode": "copy_only_no_hardlinks_no_deletion", "assets": copied,
        }
        (output_dir / "prepare_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"prepared": True, "output_dir": str(output_dir), "asset_count": 10,
                          "manifest_sha256": COMPACT_MANIFEST_SHA, "obsolete_not_copied": sorted(obsolete)}, ensure_ascii=False))
        return 0
    except ReplaySafetyError as exc:
        print(f"R3C_COMPACT_PACKAGE_REJECTED: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
