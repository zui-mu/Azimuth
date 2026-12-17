"""Validate portable expanded fixed-case manifests and build isolated input bundles.

Public portable manifests use only logical case IDs, relative paths, and hashes.
No output/training historical paths, reference poses/meshes/answers, or labels are
allowed. Includes copy-only builder for the R3-D audit bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_safety import ReplaySafetyError, sha_file, validate_new_output_root, is_link_like  # noqa: E402

EXPECTED_CASE_COUNT = 8
FROZEN_CASE_IDS = (
    "golden_paired_blind_01_combined_same_varied",
    "dev_paired_devel_01_base_plain",
    "dev_paired_devel_01_base_varied",
    "dev_paired_devel_01_combined_opposite_plain",
    "dev_paired_devel_01_combined_opposite_varied",
    "dev_paired_devel_01_left_plain",
    "dev_paired_devel_01_left_varied",
    "dev_paired_devel_04_combined_same_plain",
)
CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
FORBIDDEN_REL_TOKENS = ("outputs/training", "reference", "label", "labels", "golden", "pose.npz", "mesh.npz", "scoring")


def validate_manifest_document(doc):
    if not isinstance(doc, dict):
        raise ReplaySafetyError("portable case manifest must be a JSON object")
    if doc.get("schema_version") != 1 or doc.get("stage") not in ("R3-D", "R3-C", "R3-B"):
        raise ReplaySafetyError("portable case manifest schema_version/stage mismatch")
    cases = doc.get("cases")
    if not isinstance(cases, list) or len(cases) != EXPECTED_CASE_COUNT:
        raise ReplaySafetyError(f"portable case manifest must contain exactly {EXPECTED_CASE_COUNT} cases")
    expected_ids = doc.get("expected_case_ids")
    if not isinstance(expected_ids, list) or len(expected_ids) != EXPECTED_CASE_COUNT or len(set(expected_ids)) != EXPECTED_CASE_COUNT:
        raise ReplaySafetyError("portable case manifest expected_case_ids must be 8 unique ids")
    if doc.get("expected_case_count") != EXPECTED_CASE_COUNT:
        raise ReplaySafetyError("portable case manifest expected_case_count must be 8")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ReplaySafetyError("portable case entry must be an object")
        lid = case.get("logical_id")
        if not isinstance(lid, str) or not CASE_ID_RE.fullmatch(lid) or ".." in lid or lid in seen:
            raise ReplaySafetyError(f"invalid or duplicate logical case id: {lid!r}")
        seen.add(lid)
        rel_dir = case.get("relative_directory")
        if not isinstance(rel_dir, str) or not rel_dir or Path(rel_dir).is_absolute() or ".." in Path(rel_dir).parts or "\\" in rel_dir:
            raise ReplaySafetyError(f"invalid relative_directory for {lid}: {rel_dir!r}")
        if rel_dir != f"cases/{lid}":
            raise ReplaySafetyError(f"portable relative directory must be cases/<logical_id> for {lid}: {rel_dir!r}")
        tail_parts = Path(rel_dir).parts[2:]
        if tail_parts or any(tok in " ".join(tail_parts).lower() for tok in FORBIDDEN_REL_TOKENS):
            raise ReplaySafetyError(f"forbidden relative_directory token for {lid}: {rel_dir!r}")
        cameras_rel = case.get("cameras_relative_path", "cameras.json")
        if cameras_rel != "cameras.json":
            raise ReplaySafetyError(f"invalid cameras_relative_path for {lid}: {cameras_rel!r}")
        cam_sha = case.get("camera_sha256")
        if not isinstance(cam_sha, str) or len(cam_sha) != 64:
            raise ReplaySafetyError(f"invalid camera_sha256 for {lid}")
        images = case.get("images")
        if not isinstance(images, list) or len(images) != 3:
            raise ReplaySafetyError(f"expected exactly 3 images for {lid}")
        cam_ids = []
        for img in images:
            if not isinstance(img, dict):
                raise ReplaySafetyError(f"invalid image entry for {lid}")
            cid = img.get("camera_id")
            irel = img.get("image")
            sha = img.get("sha256")
            if not isinstance(cid, str) or not cid or cid in cam_ids:
                raise ReplaySafetyError(f"invalid/duplicate camera_id for {lid}: {cid!r}")
            cam_ids.append(cid)
            if not isinstance(irel, str) or not irel or Path(irel).is_absolute() or ".." in Path(irel).parts or "\\" in irel:
                raise ReplaySafetyError(f"invalid relative image path for {lid}: {irel!r}")
            if any(tok in irel.lower() for tok in FORBIDDEN_REL_TOKENS):
                raise ReplaySafetyError(f"forbidden image path token for {lid}: {irel!r}")
            if not isinstance(sha, str) or len(sha) != 64:
                raise ReplaySafetyError(f"invalid image sha256 for {lid}")
        if len(set(cam_ids)) != 3:
            raise ReplaySafetyError(f"camera ids must be unique for {lid}")
    if seen != set(expected_ids) or [c["logical_id"] for c in cases] != expected_ids:
        raise ReplaySafetyError("portable case ids do not match expected_case_ids order/set")
    if tuple(expected_ids) != FROZEN_CASE_IDS:
        raise ReplaySafetyError("portable case ids do not match the frozen eight-case identity set/order")
    return cases


def _validate_portable_input_cases(cases, input_root, *, verify_hashes=True):
    input_root = Path(input_root).resolve()
    if not input_root.is_dir():
        raise ReplaySafetyError(f"input root is not a directory: {input_root}")
    records = []
    for case in cases:
        lid = case["logical_id"]
        cdir = (input_root / case["relative_directory"]).resolve()
        if not cdir.is_relative_to(input_root) or not cdir.is_dir():
            raise ReplaySafetyError(f"case directory missing or escapes input root: {lid}")
        cams = cdir / "cameras.json"
        if not cams.is_file():
            raise ReplaySafetyError(f"cameras.json missing for {lid}")
        if is_link_like(cams):
            raise ReplaySafetyError(f"cameras.json must not be a link for {lid}")
        if verify_hashes and sha_file(cams) != case["camera_sha256"]:
            raise ReplaySafetyError(f"cameras.json hash mismatch for {lid}")
        img_records = []
        allowed_files = {"cameras.json"}
        for img in case["images"]:
            p = (cdir / img["image"]).resolve()
            if not p.is_relative_to(cdir) or not p.is_file():
                raise ReplaySafetyError(f"image missing or escapes case for {lid}/{img['image']}")
            if is_link_like(p):
                raise ReplaySafetyError(f"portable input must not be a link for {lid}/{img['image']}")
            if verify_hashes and sha_file(p) != img["sha256"]:
                raise ReplaySafetyError(f"image hash mismatch for {lid}/{img['image']}")
            allowed_files.add(Path(img["image"]).as_posix())
            img_records.append({"camera_id": img["camera_id"], "image": img["image"], "source": str(p), "sha256": img["sha256"]})
        actual = set()
        for p in cdir.rglob("*"):
            if p.is_file() or p.is_symlink():
                if is_link_like(p):
                    raise ReplaySafetyError(f"portable input contains link for {lid}: {p.relative_to(cdir).as_posix()}")
                actual.add(p.relative_to(cdir).as_posix())
        if actual != allowed_files:
            raise ReplaySafetyError(f"portable case directory contains unexpected files for {lid}: {sorted(actual - allowed_files)}")
        for item in actual:
            for forbidden in ("reference", "labels", "label", "pose.npz", "mesh.npz", "golden", "scoring"):
                if forbidden in item.lower():
                    raise ReplaySafetyError(f"forbidden input file for {lid}: {item}")
        records.append({"logical_id": lid, "source_dir": str(cdir), "cameras_source": str(cams),
                        "cameras_sha256": case["camera_sha256"], "images": img_records})
    return records


def normalize_fixed_cases_for_replay(manifest_path, input_root, *, verify_hashes=True):
    """Accept portable manifest or legacy golden-cases shape; return validated replay records."""
    manifest_path = Path(manifest_path).resolve()
    input_root = Path(input_root).resolve()
    if not manifest_path.is_file():
        raise ReplaySafetyError(f"fixed cases manifest missing: {manifest_path}")
    if not input_root.is_dir():
        raise ReplaySafetyError(f"input root is not a directory: {input_root}")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ReplaySafetyError(f"invalid fixed cases manifest JSON: {exc}") from exc
    raw_cases = doc.get("cases")
    if not isinstance(raw_cases, list) or len(raw_cases) != EXPECTED_CASE_COUNT:
        raise ReplaySafetyError("fixed case manifest must contain exactly 8 cases")
    ids = [c.get("logical_id") for c in raw_cases if isinstance(c, dict)]
    if len(ids) != len(raw_cases) or len(set(ids)) != len(ids):
        raise ReplaySafetyError("fixed case ids must be 8 unique strings")
    if tuple(ids) != FROZEN_CASE_IDS:
        raise ReplaySafetyError("fixed case ids do not match the frozen eight-case identity set/order")
    portable_shape = "relative_directory" in raw_cases[0] if raw_cases else False
    if portable_shape:
        cases = validate_manifest_document(doc)
        if doc.get("expected_case_count") != 8 or tuple(doc.get("expected_case_ids", ())) != FROZEN_CASE_IDS:
            raise ReplaySafetyError("portable manifest expected case metadata mismatch")
        return _validate_portable_input_cases(cases, input_root, verify_hashes=verify_hashes)
    # legacy R3-A golden_cases compatibility shape
    cases = []
    for raw in raw_cases:
        rel = raw.get("source_relative_path")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ReplaySafetyError(f"invalid legacy case source_relative_path for {raw['logical_id']}")
        images = raw.get("images")
        if not isinstance(images, list) or len(images) != 3:
            raise ReplaySafetyError(f"legacy golden case must have 3 images: {raw['logical_id']}")
        cases.append({
            "logical_id": raw["logical_id"], "relative_directory": rel, "cameras_relative_path": "cameras.json",
            "camera_sha256": raw.get("camera_sha256"),
            "images": [{"camera_id": i.get("camera_id"), "image": i.get("image"), "sha256": i.get("sha256")} for i in images],
        })
    out = []
    for case in cases:
        lid = case["logical_id"]
        cdir = (input_root / case["relative_directory"]).resolve()
        if not cdir.is_relative_to(input_root) or not cdir.is_dir():
            raise ReplaySafetyError(f"case directory missing or escapes input root: {lid}")
        cams = cdir / "cameras.json"
        if not cams.is_file():
            raise ReplaySafetyError(f"cameras.json missing for {lid}")
        if verify_hashes and sha_file(cams) != case["camera_sha256"]:
            raise ReplaySafetyError(f"cameras.json hash mismatch for {lid}")
        img_records = []
        for img in case["images"]:
            p = (cdir / img["image"]).resolve()
            if not p.is_relative_to(cdir) or not p.is_file():
                raise ReplaySafetyError(f"image missing or escapes case for {lid}/{img['image']}")
            if verify_hashes and sha_file(p) != img["sha256"]:
                raise ReplaySafetyError(f"image hash mismatch for {lid}/{img['image']}")
            img_records.append({"camera_id": img["camera_id"], "image": img["image"], "source": str(p), "sha256": img["sha256"]})
        out.append({"logical_id": lid, "source_dir": str(cdir), "cameras_source": str(cams),
                    "cameras_sha256": case["camera_sha256"], "images": img_records})
    return out


def load_and_validate_manifest(manifest_path, input_root=None, verify_hashes=True):
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise ReplaySafetyError(f"portable case manifest missing: {manifest_path}")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ReplaySafetyError(f"invalid portable case manifest JSON: {exc}") from exc
    cases = validate_manifest_document(doc)
    if input_root is not None:
        _validate_portable_input_cases(cases, input_root, verify_hashes=verify_hashes)
    return doc, cases


def build_portable(golden_path, source_input_root, manifest_out, bundle_out, source_root):
    golden_path = Path(golden_path).resolve()
    source_input_root = Path(source_input_root).resolve()
    manifest_out = Path(manifest_out).resolve()
    bundle_out = Path(bundle_out)
    if manifest_out.exists() or manifest_out.is_symlink():
        raise ReplaySafetyError(f"refusing overwrite existing manifest_out: {manifest_out}")
    if not golden_path.is_file():
        raise ReplaySafetyError(f"golden cases manifest missing: {golden_path}")
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    raw_cases = golden.get("cases")
    if not isinstance(raw_cases, list) or len(raw_cases) != EXPECTED_CASE_COUNT:
        raise ReplaySafetyError("golden cases manifest must have 8 cases")
    bundle_root = validate_new_output_root(bundle_out, source_root, protected_roots=[source_input_root], label="portable input bundle")
    # validate source case paths/hashes before creating output
    prepared = []
    seen = set()
    for raw in raw_cases:
        lid = raw.get("logical_id")
        if not isinstance(lid, str) or not CASE_ID_RE.fullmatch(lid) or lid in seen:
            raise ReplaySafetyError(f"invalid/duplicate golden case id: {lid!r}")
        seen.add(lid)
        rel = raw.get("source_relative_path")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ReplaySafetyError(f"invalid golden source_relative_path for {lid}: {rel!r}")
        cdir = (source_input_root / rel).resolve()
        if not cdir.is_relative_to(source_input_root) or not cdir.is_dir():
            raise ReplaySafetyError(f"golden case directory missing or escaping root: {rel}")
        cams = cdir / "cameras.json"
        if not cams.is_file() or sha_file(cams) != raw["camera_sha256"]:
            raise ReplaySafetyError(f"golden cameras hash mismatch for {lid}")
        images = []
        for img in raw.get("images", []):
            irel = img.get("image")
            if not isinstance(irel, str) or not irel or Path(irel).is_absolute() or ".." in Path(irel).parts or "\\" in irel:
                raise ReplaySafetyError(f"invalid golden image path for {lid}: {irel!r}")
            ip = (cdir / irel).resolve()
            if not ip.is_relative_to(cdir) or not ip.is_file() or sha_file(ip) != img["sha256"]:
                raise ReplaySafetyError(f"golden image missing or hash mismatch for {lid}/{irel}")
            if any(tok in irel.lower() for tok in FORBIDDEN_REL_TOKENS):
                raise ReplaySafetyError(f"forbidden golden image path token for {lid}: {irel!r}")
            images.append({"camera_id": img["camera_id"], "image": irel, "sha256": img["sha256"], "source": str(ip)})
        if len(images) != 3:
            raise ReplaySafetyError(f"golden case must have 3 images: {lid}")
        # reject forbidden files in source dir? only copy explicit allowed files; check reference/label/prediction presence not required, but ensure copied only explicit
        prepared.append({"logical_id": lid, "kind": raw.get("kind"), "style": raw.get("style"),
                         "action_lineage": raw.get("action_lineage"), "relative_directory": f"cases/{lid}",
                         "cameras_relative_path": "cameras.json", "camera_sha256": raw["camera_sha256"],
                         "images": [{"camera_id": i["camera_id"], "image": i["image"], "sha256": i["sha256"]} for i in images],
                         "source_dir": str(cdir), "source_cameras": str(cams), "source_images": images})
    doc = {
        "schema_version": 1, "stage": "R3-D",
        "description": "Portable fixed eight expanded cases; relative logical paths and hashes only; no historical outputs hierarchy, reference poses/meshes, answers or labels.",
        "expected_case_count": EXPECTED_CASE_COUNT,
        "expected_case_ids": [c["logical_id"] for c in prepared],
        "logical_case_ids": [c["logical_id"] for c in prepared],
        "distinct_action_lineages": sorted({c["action_lineage"] for c in prepared}),
        "source_manifest_identity": {"kind": "r3a_golden_cases", "sha256": sha_file(golden_path)},
        "reference_or_answer_inputs_allowed": False,
        "cases": [{k: v for k, v in c.items() if k not in ("source_dir", "source_cameras", "source_images")} for c in prepared],
    }
    validate_manifest_document(doc)
    bundle_root.mkdir(parents=False, exist_ok=False)
    receipt_cases = []
    for c in prepared:
        cdest = bundle_root / c["relative_directory"]
        cdest.mkdir(parents=True, exist_ok=False)
        cameras_dest = cdest / "cameras.json"
        with open(c["source_cameras"], "rb") as fin, open(cameras_dest, "xb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
        if sha_file(cameras_dest) != c["camera_sha256"]:
            raise ReplaySafetyError(f"post-copy cameras hash mismatch: {c['logical_id']}")
        copied_images = []
        for img in c["source_images"]:
            dest = cdest / img["image"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(img["source"], "rb") as fin, open(dest, "xb") as fout:
                shutil.copyfileobj(fin, fout, 1 << 20)
            if sha_file(dest) != img["sha256"]:
                raise ReplaySafetyError(f"post-copy image hash mismatch: {c['logical_id']}/{img['image']}")
            copied_images.append({"camera_id": img["camera_id"], "image": img["image"], "sha256": img["sha256"], "path": str(dest)})
        receipt_cases.append({"logical_id": c["logical_id"], "destination": str(cdest), "camera_sha256": c["camera_sha256"], "images": copied_images})
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_out, "x", encoding="utf-8") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    receipt = {"schema_version": 1, "stage": "R3-D", "utc": datetime.now(timezone.utc).isoformat(),
               "source_manifest_identity": doc["source_manifest_identity"], "portable_manifest": str(manifest_out),
               "portable_manifest_sha256": sha_file(manifest_out), "bundle_root": str(bundle_root),
               "case_count": len(prepared), "copy_mode": "copy_only_no_hardlinks_no_deletion", "cases": receipt_cases}
    (bundle_root / "prepare_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"built": True, "manifest": str(manifest_out), "manifest_sha256": sha_file(manifest_out),
                      "bundle": str(bundle_root), "cases": len(prepared)}, ensure_ascii=False))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--input-root", type=Path)
    v.add_argument("--skip-hashes", action="store_true")
    b = sub.add_parser("build")
    b.add_argument("--golden-cases", type=Path, required=True)
    b.add_argument("--source-input-root", type=Path, required=True)
    b.add_argument("--manifest-out", type=Path, required=True)
    b.add_argument("--bundle-out", type=Path, required=True)
    b.add_argument("--source-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            doc, cases = load_and_validate_manifest(args.manifest, args.input_root, verify_hashes=not args.skip_hashes)
            print(json.dumps({"valid": True, "cases": len(cases), "ids": [c["logical_id"] for c in cases]}, ensure_ascii=False))
            return 0
        return build_portable(args.golden_cases, args.source_input_root, args.manifest_out, args.bundle_out, args.source_root.resolve())
    except ReplaySafetyError as exc:
        print(f"PORTABLE_CASES_REJECTED: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
