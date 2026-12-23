"""Course-8.2 Gate feature reconstruction and identity comparison.

Only the approved new_train/new_validation splits are loaded.  Reuses the
lower-level manifest/evidence loaders and shared inference network; it never
calls the full Regression dataset loader and never reads historical Gate
probabilities as input features.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from azimuth.core.assets import asset_path
from azimuth.prediction.unified._core.body import BodyModel, axis_angle_to_matrix
from azimuth.prediction.unified._core.contact_data import load_inputs, read_triplet
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.mirror_frame import SagittalFrame, sagittal_basis
from azimuth.prediction.unified._core.mirror_gate import GeometryFeatures, FEATURES, ORDER, SIDES
from azimuth.prediction.unified._core.upper_model import UpperPose, validate_regression_checkpoint
from training.datasets.contact_gate_dataset import validate
from training.datasets.pose_regression_dataset import (
    load_evidence, load_new_split, validate_split_identity,
)


def _sha(path):
    path = Path(path)
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def manifest_identity(manifest, data_root):
    root = Path(data_root).resolve()
    data = _read(manifest)
    rows = data.get("examples", data.get("rows")) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("Gate manifest must contain examples/rows")
    allowed = {"train": "new_train", "val": "new_validation", "validation": "new_validation"}
    by_split = {"new_train": [], "new_validation": []}
    for row in rows:
        split = allowed.get(row.get("split"))
        if split is not None:
            by_split[split].append(row)
    if len(by_split["new_train"]) != 96 or len(by_split["new_validation"]) != 48:
        raise ValueError(f"Gate manifest allowed split counts differ: {[(k, len(v)) for k, v in by_split.items()]}")
    report = {}
    for split, split_rows in by_split.items():
        poses = {row["pose_sha256"] for row in split_rows}
        images = {digest for row in split_rows for digest in row.get("image_sha256", {}).values()}
        report[split] = {
            "rows": len(split_rows),
            "unique_ids": len({row["id"] for row in split_rows}),
            "unique_numeric_poses": len(poses),
            "families": len({row["family"] for row in split_rows}),
            "family_list": sorted({row["family"] for row in split_rows}),
            "image_hashes": len(images), "pose_hashes": len(poses),
            "appearance": dict(Counter(row.get("appearance") for row in split_rows)),
            "hand_state": dict(Counter(row.get("hand_state") for row in split_rows)),
            "lift_side": dict(Counter(row.get("lift_side") for row in split_rows)),
            "camera_ids_sets": sorted({tuple(row.get("camera_ids", ())) for row in split_rows}),
            "_pose_set": poses, "_image_set": images,
        }
    train, dev = report["new_train"], report["new_validation"]
    overlap = {
        "families": sorted({row["family"] for row in by_split["new_train"]} &
                           {row["family"] for row in by_split["new_validation"]}),
        "pose_hashes": sorted(train["_pose_set"] & dev["_pose_set"]),
        "image_hashes": sorted(train["_image_set"] & dev["_image_set"]),
    }
    if any(overlap.values()):
        raise ValueError(f"Gate train/development identity overlap: {overlap}")
    for value in report.values():
        value.pop("_pose_set"); value.pop("_image_set")
    manifest_path = Path(manifest).resolve()
    try:
        manifest_rel = manifest_path.relative_to(root).as_posix()
    except ValueError:
        manifest_rel = str(manifest_path)
    return {
        "manifest": {"path": manifest_rel, "sha256": _sha(manifest_path)},
        "counts": {k: v["rows"] for k, v in report.items()},
        "split_report": report, "train_development_overlap": overlap,
    }


def _load_regression(body, checkpoint_path):
    official_path = asset_path("unified.regress900")
    official = torch.load(official_path, map_location="cpu", weights_only=True)
    if checkpoint_path is None:
        return UpperPose(body, official["model_state"]).eval(), {
            "kind": "original", "asset": "unified.regress900",
            "sha256": _sha(official_path), "variant": "regress", "step": 900,
            "source_variant": "regress",
        }
    state, metadata = validate_regression_checkpoint(
        checkpoint_path, base_state=official["model_state"], require_candidate=False)
    metadata = json.loads(json.dumps(metadata, default=str))
    metadata.pop("path", None)
    return UpperPose(body, state).eval(), metadata


def build_gate_data(*, manifest, data_root, evidence_root, regression_checkpoint=None,
                    smplx_path=None, palm_regions_path=None, threads=3, verify=True):
    torch.set_num_threads(threads)
    root = Path(data_root).resolve()
    evidence_root = Path(evidence_root).resolve()
    manifest = Path(manifest).resolve()
    body_path = Path(smplx_path).resolve() if smplx_path is not None else asset_path("smplx_neutral")
    regions_path = Path(palm_regions_path).resolve() if palm_regions_path is not None else asset_path("unified.palm_regions")
    body = BodyModel(body_path)
    regions = _read(regions_path)
    model, upstream = _load_regression(body, regression_checkpoint)
    geometry = GeometryFeatures(body, regions)
    data = {}
    source_rows = {}
    for split in ("new_train", "new_validation"):
        # Explicitly load only the two allowed new splits through underlying helpers.
        rows = load_new_split(manifest, split, root, verify=verify)
        evidence, evidence_meta = load_evidence(evidence_root, split, rows)
        source_rows[split] = (rows, evidence, evidence_meta)
        content = []
        for sample in rows:
            triplet = read_triplet(sample.views, sample.furniture, sample.camera_ids)
            asset = triplet.asset
            if verify and asset != _read(sample.furniture):
                raise ValueError(f"Gate furniture differs from manifest asset: {sample.uid}")
            images, camera = load_inputs(triplet)
            evidence_item = evidence[sample.uid]
            with torch.inference_mode():
                _, debug = model(
                    images[None].float() / 127.5 - 1.0, camera[None],
                    *contact_geometry_inputs(asset, 1, "cpu"),
                    evidence={name: value[None] for name, value in evidence_item.items()})
                upper = debug["upper"]
                q, t = upper["seed_pose"][0], upper["translation"][0]
                vertices, joints = body(q, t)
                rotation = body.model_to_chair @ axis_angle_to_matrix(q[0])
                frame = SagittalFrame(sagittal_basis(rotation[None], (joints[2] - joints[1])[None]))
                features, valid = geometry.extract(evidence_item, vertices, asset, frame, joints[0])
            for i, side in enumerate(SIDES):
                known = bool(sample.rail_known[i] and sample.thigh_known[i])
                if not known:
                    continue
                state = "rail" if sample.rail_contact[i] else "thigh" if sample.thigh_contact[i] else "free"
                content.append({
                    "uid": sample.uid, "family": sample.family, "appearance": sample.appearance,
                    "side": side, "active": sample.hand_side == side, "label": state,
                    "valid": bool(valid[i]), "camera_ids": list(sample.camera_ids),
                    "features": [float(value) for value in features[i].tolist()],
                })
        if len(content) != 2 * len(rows):
            raise ValueError(f"Gate reconstruction missing hand rows in {split}: {len(content)} != {2 * len(rows)}")
        data[split] = content
        print("GATE_FEATURES_BUILT", split, len(rows), len(content), flush=True)
    validate(data)
    train_rows, train_evidence, train_emeta = source_rows["new_train"]
    dev_rows, dev_evidence, dev_emeta = source_rows["new_validation"]
    split_isolation = validate_split_identity(train_rows, dev_rows)
    def _sanitize_meta(meta):
        return {key: value for key, value in (meta or {}).items()
                if key in ("sha256", "bytes", "sample_count", "splits", "keys")}
    identity = {
        "schema": "course82_gate_feature_identity_v1",
        "manifest": manifest_identity(manifest, root),
        "allowed_splits": ["new_train", "new_validation"],
        "forbidden_splits_never_opened": ["new_test", "blind_plain", "blind_varied", "historical_ai", "old_internal", "old_archive", "old_armchair"],
        "split_isolation": split_isolation,
        "rows": {split: len(rows) for split, rows in data.items()},
        "feature_fields": list(FEATURES), "state_order": list(ORDER), "side_order": list(SIDES),
        "features": {
            "source": "course inference GeometryFeatures.extract from frozen Local evidence, furniture, SMPL-X and Regression upper.seed_pose",
            "units": {"rail_second_patch_m": "metre", "thigh_second_patch_m": "metre",
                      "valid_patch_fraction": "fraction [0,1]", "multi_view_palm_confidence": "confidence [0,1]",
                      "normal_available": "0/1", "canonical_normal_down": "right-hand-frame normal -Z component"},
            "feature_order": list(FEATURES), "left_right_order": list(SIDES),
        },
        "upstream": {
            "regression": upstream,
            "smplx": {"asset": "smplx_neutral", "sha256": _sha(body_path)},
            "palm_regions": {"asset": "unified.palm_regions", "sha256": _sha(regions_path)},
            "evidence": {"new_train": _sanitize_meta(train_emeta),
                         "new_validation": _sanitize_meta(dev_emeta)},
            "visual_evidence_stage": "frozen post-Local calibrated evidence cache; Gate output probabilities are never used as inputs",
            "regression_pose_key": "upper.seed_pose",
        },
        "data_sha256": sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    return data, identity, source_rows


def compare_gate_data(candidate, reference, *, tolerance=1e-6):
    validate(candidate)
    validate(reference)
    ours = {(row["uid"], row["side"]): row for split in ("new_train", "new_validation")
            for row in candidate[split]}
    ref = {(row["uid"], row["side"]): row for split in ("new_train", "new_validation")
           for row in reference[split]}
    if set(ours) != set(ref):
        return {"passed": False, "missing_ours": sorted(set(ref) - set(ours))[:10],
                "missing_reference": sorted(set(ours) - set(ref))[:10]}
    rows = []
    feature_abs = []
    mismatches = []
    for key in sorted(ours):
        a, b = ours[key], ref[key]
        metadata_equal = all(a.get(field) == b.get(field) for field in
                             ("uid", "family", "appearance", "camera_ids", "side", "active", "label", "valid"))
        diffs = [abs(float(x) - float(y)) for x, y in zip(a["features"], b["features"], strict=True)]
        max_abs = max(diffs) if diffs else 0.0
        feature_abs.extend(diffs)
        if not metadata_equal or max_abs > tolerance:
            mismatches.append({"uid": key[0], "side": key[1], "metadata_equal": metadata_equal,
                               "max_abs_diff": max_abs, "ours": a["features"], "reference": b["features"]})
        rows.append({"uid": key[0], "side": key[1], "metadata_equal": metadata_equal, "max_abs_diff": max_abs})
    values = np.asarray(feature_abs, dtype=float)
    return {
        "passed": not mismatches,
        "total_side_rows": len(rows),
        "compared_features": len(feature_abs),
        "tolerance": tolerance,
        "max_abs_error": float(values.max()) if len(values) else 0.0,
        "mean_abs_error": float(values.mean()) if len(values) else 0.0,
        "median_abs_error": float(np.median(values)) if len(values) else 0.0,
        "p95_abs_error": float(np.percentile(values, 95)) if len(values) else 0.0,
        "out_of_tolerance_count": len(mismatches),
        "out_of_tolerance_rows": mismatches[:20],
        "all_metadata_and_validity_equal": all(r["metadata_equal"] for r in rows),
        "row_order_equal": [ (r["uid"], r["side"]) for split in ("new_train", "new_validation") for r in candidate[split] ] ==
                           [ (r["uid"], r["side"]) for split in ("new_train", "new_validation") for r in reference[split] ],
        "rows": rows,
    }
