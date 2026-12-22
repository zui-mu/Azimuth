"""Stage-ordered standalone course inference and constrained refinement."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import torch

import cv2
import PIL

from .contracts import validate_case_inputs
from .core.assets import (asset_path, course_root, get_asset_root,
                          verify_all_assets, unified_assets_dir)
from .export import export_run
from .prediction.unified.evidence_contract import (CACHE_VERSION, evidence_digest,
                                                   input_identity)
from .prediction.unified.runtime import UnifiedV1
from .prediction.unified._core.contact_data import load_inputs, read_triplet
from .prediction.unified.frontend import Frontend
from .prediction.unified.manifest import verify_manifest
from .solver.refiner.geometry_refiner import GeometryRefiner, physical_metrics


VERIFY_ONLY_WEIGHTS = ("unified.local", "unified.regress900",
                       "unified.gate_240", "unified.decoder_30")


def _sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _module_origins():
    import azimuth.core.assets
    import azimuth.prediction.unified.runtime
    import azimuth.prediction.unified.frontend
    import azimuth.solver.refiner.geometry_refiner
    import azimuth.solver.refiner.lower_refiner
    import azimuth.solver.refiner.upper_refiner
    modules = (
        azimuth.core.assets,
        azimuth.prediction.unified.runtime,
        azimuth.prediction.unified.frontend,
        azimuth.solver.refiner.geometry_refiner,
        azimuth.solver.refiner.lower_refiner,
        azimuth.solver.refiner.upper_refiner,
    )
    return {module.__name__: {"file": str(Path(module.__file__).resolve()),
                              "sha256": _sha256(module.__file__)} for module in modules}


def _software():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
    }


def verify_only(config_path=None):
    verify_all_assets()
    manifest = verify_manifest()
    model = UnifiedV1()
    weights = {name: {"sha256": _sha256(asset_path(name)),
                      "bytes": asset_path(name).stat().st_size}
               for name in VERIFY_ONLY_WEIGHTS}
    return {
        "status": "verified",
        "manifest_entries_checked": len(manifest["files"]),
        "model_weights": weights,
        "asset_root": str(get_asset_root()),
    }


def run_case(views, furniture, output_dir, *, camera_ids=None, config_path=None):
    views, furniture = validate_case_inputs(Path(views), Path(furniture))
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError(f"Output directory already exists and will not be overwritten: {output_dir}")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = datetime.now(timezone.utc)
    stage_ms = {}
    messages = (
        "正在加载人体、家具及模型",
        "正在提取三视图视觉证据",
        "正在执行自训练模型预测",
        "正在计算人体初始姿态",
        "正在执行几何搜索与逆运动学",
        "正在保存最终结果",
    )

    def begin(index):
        print(f"[{index}/6] {messages[index - 1]}", flush=True)
        return time.perf_counter()

    def finish(index, begun):
        elapsed = 1000. * (time.perf_counter() - begun)
        stage_ms[messages[index - 1]] = elapsed
        print(f"[{index}/6] {messages[index - 1]} ({elapsed:.1f} ms)", flush=True)
        return elapsed

    begun = begin(1)
    manifest = verify_manifest()
    asset_paths = verify_all_assets()
    baseline_model = UnifiedV1()
    refiner = GeometryRefiner(baseline_model)
    finish(1, begun)

    begun = begin(2)
    triplet = read_triplet(views, furniture, camera_ids=camera_ids)
    identity = input_identity(triplet)
    frontend = Frontend(unified_assets_dir(), baseline_model.config["keypoint_confidence_min"])
    evidence, frontend_trace = frontend.read(triplet)
    images, cameras = load_inputs(triplet)
    finish(2, begun)

    begun = begin(3)
    before = baseline_model.predict_tensors(images, cameras, triplet.asset, evidence)
    before["evidence"] = evidence
    before["input_identity"] = identity
    before["evidence_identity"] = dict(
        kind="fresh",
        source_fingerprint=identity["fingerprint"],
        cache_key=None,
        schema_version=CACHE_VERSION,
        payload_sha256=evidence_digest(evidence),
    )
    before["trace"]["frontend"] = frontend_trace
    finish(3, begun)

    begun = begin(4)
    asset = json.loads(furniture.read_text(encoding="utf-8-sig"))
    v1_metrics = physical_metrics(before["vertices"], baseline_model.body, asset)
    finish(4, begun)

    begun = begin(5)
    after = refiner.refine(before, asset, evidence)
    refined_metrics = physical_metrics(after["vertices"], baseline_model.body, asset)
    finish(5, begun)

    begun = begin(6)
    asset_manifest = json.loads((course_root() / "configs" / "assets_manifest.json")
                                .read_text(encoding="utf-8"))
    manifest_asset = asset_manifest["assets"]
    trace = dict(after["refiner_trace"])
    trace["receipt"] = {
        "schema_version": 1,
        "course_manifest_sha256": _sha256(course_root() / "configs" / "unified_manifest.json"),
        "asset_manifest_sha256": _sha256(course_root() / "configs" / "assets_manifest.json"),
        "input_identity": identity,
        "evidence_identity": before["evidence_identity"],
        "coordinates": {
            "pose": "smplx_native_local_axis_angle_rad",
            "translation": "smplx_native_xyz_m",
            "packed": "first_22_local_axis_angle_rad_then_native_translation_m",
            "vertices_and_joints": "furniture_xyz_m",
            "furniture_from_native": "(-x,z,y)",
        },
        "npz": {
            "filename": "result.npz",
            "stages": {"v1_": "unified_v1", "refined_": "geometry_refiner_v2_selected"},
            "shared_faces": "smplx_neutral_indexed_topology",
        },
    }
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_record = {
        "run_id": run_id,
        "started_utc": started.isoformat(),
        "status": "success",
        "case": views.name,
        "command": [sys.executable, "-B", "main.py", *sys.argv[1:]],
        "input_identity": identity,
        "model_assets": {name: {"path": str(path),
                                "sha256": manifest_asset[name]["sha256"],
                                "bytes": manifest_asset[name]["bytes"]}
                         for name, path in asset_paths.items()},
        "manifest": {"path": "configs/unified_manifest.json",
                     "sha256": _sha256(course_root() / "configs" / "unified_manifest.json"),
                     "files": len(manifest["files"])},
        "module_origins": _module_origins(),
        "software": _software(),
        "device": "cpu",
        "threads": {"torch": torch.get_num_threads(),
                    "torch_interop": torch.get_num_interop_threads(),
                    "opencv": cv2.getNumThreads()},
        "stage_times_ms": {
            **stage_ms,
            "refiner_reported": after.get("refiner_trace", {}).get("stage_times_ms"),
        },
        "model_updates": 0,
        "config_sha256": _sha256(config_path) if config_path else None,
        "decision_summary": {field: trace[field] for field in
                             ("mode", "chosen", "frozen_hand_route", "applied_route")},
    }
    metrics = {
        "current_measured": {
            "v1": v1_metrics,
            "refined": refined_metrics,
            "decision": {field: trace[field] for field in
                         ("mode", "chosen", "frozen_hand_route", "applied_route", "motion")},
        },
        "historical_equivalent": None,
        "independent_score": None,
        "unmeasured": ["projection error", "reference-pose distance",
                       "historical joint pass classification"],
        "evidence_insufficient": [],
    }
    export_run(output_dir, before, after, baseline_model.body.faces,
               trace, run_record, metrics)
    finish(6, begun)
    return output_dir
