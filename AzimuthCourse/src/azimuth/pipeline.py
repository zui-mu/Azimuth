"""Stage-ordered standalone course inference, refinement and presentation."""

from __future__ import annotations

from collections import Counter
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

from .contracts import (STAGE_CONTRACTS, validate_case_inputs, validate_decision,
                        validate_output_path)
from .core.assets import (asset_mode, asset_path, course_root, get_asset_root,
                          unified_asset_files, verify_all_assets)
from .export import export_run
from .prediction.unified.evidence_contract import (CACHE_VERSION, evidence_digest,
                                                   input_identity)
from .prediction.unified.runtime import UnifiedV1
from .prediction.unified._core.contact_data import load_inputs, read_triplet
from .prediction.unified._core.local_calibration import validate_local_checkpoint
from .prediction.unified.frontend import Frontend
from .prediction.unified.manifest import verify_manifest
from .solver.refiner.geometry_refiner import GeometryRefiner, SEAT_CAP_MM, TOL_MM, physical_metrics
from .solver.refiner.visual_fidelity import build_visual_context
from .solver.policy import resolve_policy
from .runtime_config import apply_runtime_config, runtime_identity
from .visualization import generate_visualizations
from .report import generate_report


VERIFY_ONLY_WEIGHTS = ("unified.local", "unified.regress900",
                       "unified.gate_240", "unified.decoder_30")


def _sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _save_json(path: Path, value):
    with Path(path).open("x", encoding="utf-8") as destination:
        json.dump(value, destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write("\n")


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
    root = Path(__file__).resolve().parents[3]
    return {module.__name__: {"file": Path(module.__file__).resolve().relative_to(root).as_posix(),
                              "sha256": _sha256(module.__file__)}
            for module in modules}


def _software():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
    }


def create_session(decoder_checkpoint=None, local_checkpoint=None, regression_checkpoint=None,
                   gate_checkpoint=None, allow_diagnostic_checkpoint=False):
    constants = json.loads(asset_path("unified.local_constants").read_text(encoding="utf-8-sig"))
    local_path = Path(local_checkpoint).resolve() if local_checkpoint is not None else asset_path("unified.local")
    _, local_identity = validate_local_checkpoint(local_path, expected_constants=constants,
                                                  expected_mode="local")
    model = UnifiedV1(decoder_checkpoint=decoder_checkpoint,
                      regression_checkpoint=regression_checkpoint,
                      gate_checkpoint=gate_checkpoint,
                             allow_diagnostic_checkpoint=allow_diagnostic_checkpoint)
    return {
        "manifest": verify_manifest(),
        "asset_paths": verify_all_assets(),
        "baseline_model": model,
        "refiner": GeometryRefiner(model),
        "decoder_checkpoint": getattr(model, "decoder_checkpoint_identity", None),
        "local_checkpoint": local_identity,
        "regression_checkpoint": getattr(model, "regression_checkpoint_identity", None),
        "gate_checkpoint": getattr(model, "gate_checkpoint_identity", None),
    }


def verify_only(config_path=None):
    runtime_config = apply_runtime_config(config_path)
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
        "asset_mode": asset_mode(),
        "asset_root": str(get_asset_root()),
        "runtime_config": runtime_config,
        "stage_contracts": sorted(STAGE_CONTRACTS),
    }


def _geometry_checks(metrics):
    counts = metrics.get("intersecting_triangles_by_component", {}) or {}
    gaps = [value for value in (metrics.get("seat_gap_mm") or {}).values() if value is not None]
    return {
        "no_triangle_intersections": all(value == 0 for value in counts.values()),
        "no_enclosed_components": not metrics.get("components_enclosed_by_human_mesh"),
        "sampled_penetration_within_tol": metrics.get("maximum_sampled_penetration_mm", 0.) <= TOL_MM + 1e-5,
        "seat_gap_in_window": bool(gaps) and all(-TOL_MM <= value <= SEAT_CAP_MM for value in gaps),
        "ground_penetration_within_tol": metrics.get("ground_penetration_mm", 0.) <= TOL_MM + 1e-5,
        "thresholds_mm": {"triangle_inset_tolerance": TOL_MM, "seat_cap": SEAT_CAP_MM},
        "scope": "refiner guard predicates computed from the current mesh; not a full static-balance or complete self-intersection certification",
    }


def _case_summary(case_name, run_record, decision, metrics, summary):
    return {
        "case": case_name,
        "computation_status": run_record.get("status"),
        "success": run_record.get("status") == "success",
        "refinement_applied": summary.get("refinement_applied"),
        "chosen": decision.get("chosen"),
        "applied_route": decision.get("applied_route"),
        "geometry_checks": (metrics.get("current_measured") or {}).get("geometry_checks"),
        "evaluation": {
            "current_measured": bool(metrics.get("current_measured")),
            "historical_equivalent": (metrics.get("historical_equivalent") or {}).get("status", "NOT_EVALUATED"),
            "independent_score": (metrics.get("independent_score") or {}).get("status", "NOT_EVALUATED"),
        },
        "stage_times_ms": run_record.get("stage_times_ms"),
        "input_identity": run_record.get("input_identity"),
        "failure_reason": run_record.get("failure_reason"),
    }


def _prediction_summary(case_name, before, after, frontend_trace, trace, run_record, metrics, asset,
                        invocation_stats=None, local_checkpoint_identity=None,
                        regress_checkpoint_identity=None, gate_checkpoint_identity=None):
    v1 = before.get("trace", {})
    route = v1.get("route", [2, 2])
    active = v1.get("active", [False, False])
    has_rails = bool(v1.get("has_rails", False))
    gate = v1.get("gate", {})
    chosen = str(trace.get("chosen", ""))
    upper_seed = trace.get("upper_seed")
    stats = invocation_stats or {}
    local_count = int(stats.get("local_invocation_count", 0))
    regress_count = int(stats.get("regress_invocation_count", 0))
    gate_count = int(stats.get("gate_invocation_count", 0))
    decoder_records = list(stats.get("decoder_invocation_records", []))
    v1_decoder_records = [row for row in decoder_records if row.get("origin") == "v1_forward"]
    refiner_records = [row for row in decoder_records if row.get("origin") == "refiner_arm_seed"]
    for row in decoder_records:
        if row["origin"] == "refiner_arm_seed":
            row["selected"] = bool("v1_arm_resolve" in chosen)
            row["selection_evidence"] = {"matched_token": "v1_arm_resolve" in chosen,
                                         "decision.chosen": chosen,
                                         "decision.upper_seed": upper_seed}
        else:
            row["selected"] = bool(chosen == "v1")
            row["selection_evidence"] = {"decision.chosen": chosen}
    decoder_selected = any(row.get("selected") for row in decoder_records)
    decoder_used = decoder_selected
    decoder_v1 = bool(has_rails and route != [2, 2])
    decoder_refiner = bool(refiner_records)
    proposals = trace.get("proposals", []) or []
    rejected = Counter(row.get("rejected") for row in proposals
                       if isinstance(row, dict) and row.get("rejected"))
    changed = bool(not torch.equal(before["pose"], after["pose"])
                   or not torch.equal(before["translation"], after["translation"]))
    vis_path = Path(run_record.get("output_dir", ".")) / "visualization" / "metadata.json"

    def _vis_metadata():
        return json.loads(vis_path.read_text(encoding="utf-8-sig")) if vis_path.is_file() else None

    return {
        "case": case_name,
        "computation_status": "success",
        "decoder_candidate": before.get("trace", {}).get("decoder_candidate"),
        "regression_candidate": regress_checkpoint_identity,
        "gate_candidate": gate_checkpoint_identity,
        "input_identity": before.get("input_identity"),
        "input_images": before.get("input_identity", {}).get("rgb_sha256"),
        "model_usage": {
            "local.pt": {
                "loaded": True, "invoked": local_count > 0, "invocation_count": local_count,
                "candidate_generated": bool((local_checkpoint_identity or {}).get("kind") == "course8_local_candidate"),
                "selected": local_count > 0,
                "used_in_final_result": local_count > 0,
                "checkpoint_identity": local_checkpoint_identity,
                "stage": "2_perception",
                "used_for": "Frontend.read -> predict_rows(local) geometric evidence calibration",
                "evidence_kind": before.get("evidence_identity", {}).get("kind"),
            },
            "regress900.pt": {
                "loaded": True, "invoked": regress_count > 0, "invocation_count": regress_count,
                "candidate_generated": bool((regress_checkpoint_identity or {}).get("kind") == "course81_regression_candidate"),
                "selected": regress_count > 0,
                "used_in_final_result": regress_count > 0,
                "checkpoint_identity": regress_checkpoint_identity,
                "stage": "3_prediction",
                "used_for": "UpperPose forward -> seed/final initial pose and contact-state logits",
                "step": (regress_checkpoint_identity or {}).get("step", 900),
            },
            "gate_240.pt": {
                "loaded": True, "invoked": gate_count > 0, "invocation_count": gate_count,
                "candidate_generated": bool((gate_checkpoint_identity or {}).get("kind") in (
                    "course82_formal_accepted_candidate", "course82_short_diagnostic_candidate",
                    "course82_initial_diagnostic_candidate")),
                "selected": gate_count > 0,
                "used_in_final_result": gate_count > 0,
                "checkpoint_identity": gate_checkpoint_identity,
                "stage": "3_prediction",
                "used_for": "contact intent route and gate probabilities; controls mutable arm joints, decoder condition and solver abstention/evidence",
                "steps": (gate_checkpoint_identity or {}).get("steps"),
                "is_formal_accepted": bool((gate_checkpoint_identity or {}).get("is_formal_accepted")),
                "is_diagnostic": bool((gate_checkpoint_identity or {}).get("is_diagnostic")),
                "route": route, "has_rails": has_rails, "sides": gate.get("sides"),
            },
            "decoder_30.pt": {
                "loaded": True, "invoked": bool(decoder_records),
                "invocation_count": len(decoder_records),
                "invocation_count_v1_forward": len(v1_decoder_records),
                "invocation_count_refiner_seed": len(refiner_records),
                "candidate_generated": bool(decoder_records),
                "candidates": decoder_records,
                "selected": decoder_selected,
                "used_in_final_result": decoder_used,
                "stage": "3_prediction" if decoder_v1 else ("5_search_seed" if decoder_refiner else "conditional_not_invoked"),
                "used_for": "v1 arm joint update where active; refiner arm-seed candidate when called",
                "condition": "has_arms and route != [2,2]; refiner arm seed when candidate generated",
                "v1_invoked": decoder_v1, "v1_active": active,
                "refiner_v1_arm_resolve_invoked": decoder_refiner,
                "refiner_upper_seed": upper_seed,
                "v1_exact_regress_output": v1.get("exact_regress_output"),
                "selection_evidence": {
                    "decision.chosen": chosen, "decision.upper_seed": upper_seed,
                    "proposal_stages": [row.get("stage") for row in proposals if isinstance(row, dict)],
                },
            },
        },
        "decision": {field: trace.get(field) for field in
                     ("mode", "chosen", "frozen_hand_route", "applied_route", "motion")},
        "refinement_applied": bool(changed),
        "refined_pose_changed_from_v1": changed,
        "frozen_hand_route": trace.get("frozen_hand_route"),
        "applied_route": trace.get("applied_route"),
        "fallback_or_protection": {
            "rail_abstentions_considered": trace.get("rail_abstentions_considered", []),
            "candidate_count": len(proposals),
            "rejected_reasons": dict(rejected),
            "selected_stage": trace.get("chosen"),
            "limits": trace.get("limits"),
        },
        "stage_times_ms": run_record.get("stage_times_ms"),
        "search_trace": trace,
        "visualization": _vis_metadata(),
    }


def run_case(views, furniture, output_dir, *, camera_ids=None, config_path=None,
             session=None, write_report=True, policy=None, candidate=None, decoder_checkpoint=None,
             local_checkpoint=None, regression_checkpoint=None, gate_checkpoint=None, allow_diagnostic_checkpoint=False):
    views, furniture = validate_case_inputs(Path(views), Path(furniture))
    runtime_config = apply_runtime_config(config_path)
    output_dir = validate_output_path(output_dir)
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
    alternate = None
    choice = {}
    if candidate:
        from .candidates import resolve_candidate
        if policy != "obstacle_v5" or session is not None or any((decoder_checkpoint, local_checkpoint,
                gate_checkpoint, regression_checkpoint, allow_diagnostic_checkpoint)):
            raise ValueError("Candidate requires isolated obstacle_v5 session")
        paths, alternate = resolve_candidate(candidate)
        local_checkpoint = paths.get("local_checkpoint")
        decoder_checkpoint = paths.get("decoder_checkpoint")
        regression_checkpoint = paths.get("regression_checkpoint")
        gate_checkpoint = paths.get("gate_checkpoint")
        choice = dict(profile=candidate, registry=_sha256(course_root() / "configs/course_candidates.json"))
    reused_session = session is not None
    if session is None:
        session = create_session(decoder_checkpoint=decoder_checkpoint,
                                 local_checkpoint=local_checkpoint,
                                 regression_checkpoint=regression_checkpoint,
                                 gate_checkpoint=gate_checkpoint,
                             allow_diagnostic_checkpoint=allow_diagnostic_checkpoint)
    else:
        if decoder_checkpoint is not None:
            requested = Path(decoder_checkpoint).resolve()
            existing = (session.get("decoder_checkpoint") or {})
            if (existing.get("kind") not in ("course6_research_candidate","course83_decoder_candidate")
                    or Path(existing.get("path", "")).resolve() != requested
                    or existing.get("sha256") != _sha256(requested)
                    or (existing.get("is_diagnostic") and not allow_diagnostic_checkpoint)):
                raise ValueError("Reused session decoder candidate differs from requested --decoder-checkpoint")
        elif (session.get("decoder_checkpoint") or {}).get("kind") == "course83_decoder_candidate":
            raise ValueError("Explicit Decoder checkpoint required for reused session")
        existing_local = session.get("local_checkpoint") or {}
        if local_checkpoint is not None:
            requested_local = Path(local_checkpoint).resolve()
            if Path(existing_local.get("path", "")).resolve() != requested_local:
                raise ValueError("Reused session Local candidate differs from requested --local-checkpoint")
        elif existing_local.get("kind") == "course8_local_candidate":
            raise ValueError("Reused session contains a Local candidate; pass the same --local-checkpoint")
        existing_reg = session.get("regression_checkpoint") or {}
        if regression_checkpoint is not None:
            requested_reg = Path(regression_checkpoint).resolve()
            if (existing_reg.get("kind") != "course81_regression_candidate"
                    or Path(existing_reg.get("path", "")).resolve() != requested_reg):
                raise ValueError("Reused session Regression candidate differs from requested --regression-checkpoint")
        elif existing_reg.get("kind") == "course81_regression_candidate":
            raise ValueError("Reused session contains a Regression candidate; pass the same --regression-checkpoint")
        existing_gate = session.get("gate_checkpoint") or {}
        if gate_checkpoint is not None:
            if existing_gate.get("is_diagnostic") and not allow_diagnostic_checkpoint:
                raise ValueError("Diagnostic Gate session requires explicit permission")
            requested_gate = Path(gate_checkpoint).resolve()
            if _sha256(requested_gate) != existing_gate.get("sha256"):
                raise ValueError("Reused Gate checkpoint content changed")
            if Path(existing_gate.get("path", "")).resolve() != requested_gate:
                raise ValueError("Reused session Gate candidate differs from requested --gate-checkpoint")
        elif existing_gate.get("kind") != "legacy_formal":
            raise ValueError("Reused session contains a Gate candidate; pass the same --gate-checkpoint")
    manifest = session["manifest"]
    asset_paths = session["asset_paths"]
    baseline_model = session["baseline_model"]
    refiner = session["refiner"]
    if refiner.model is None:
        refiner.model = baseline_model
    finish(1, begun)

    begun = begin(2)
    regress_before = int(getattr(baseline_model, "regress_invocation_count", 0))
    gate_before = int(getattr(baseline_model, "gate_invocation_count", 0))
    decoder_before = int(getattr(baseline_model, "decoder_invocation_count", 0))
    records_before = len(getattr(baseline_model, "decoder_invocation_records", []))
    triplet = read_triplet(views, furniture, camera_ids=camera_ids)
    identity = input_identity(triplet)
    frontend = Frontend(unified_asset_files(), baseline_model.config["keypoint_confidence_min"],
                        local_checkpoint=local_checkpoint)
    local_identity = frontend.local_checkpoint_identity
    evidence, frontend_trace = frontend.read(triplet)
    local_invocations = int(getattr(frontend, "local_invocation_count", 0))
    images, cameras = load_inputs(triplet)
    finish(2, begun)

    begun = begin(3)
    if alternate:
        from .prediction.dual_regression import DualRegression
        from .solver.candidate_selection import measure, select
        other = UnifiedV1(decoder_checkpoint=decoder_checkpoint, regression_checkpoint=alternate,
                          gate_checkpoint=gate_checkpoint).eval().requires_grad_(False)
        baseline_model.eval().requires_grad_(False)
        (before, second), _ = DualRegression(baseline_model, other).predict(
            images, cameras, triplet.asset, evidence)
    else:
        before = baseline_model.predict_tensors(images, cameras, triplet.asset, evidence)
    before["evidence"] = evidence
    before["input_identity"] = identity
    before["evidence_identity"] = dict(
        kind="fresh", source_fingerprint=identity["fingerprint"], cache_key=None,
        schema_version=CACHE_VERSION, payload_sha256=evidence_digest(evidence),
    )
    before["trace"]["frontend"] = frontend_trace
    finish(3, begun)

    begun = begin(4)
    asset = json.loads(furniture.read_text(encoding="utf-8-sig"))
    v1_metrics = physical_metrics(before["vertices"], baseline_model.body, asset)
    finish(4, begun)

    begun = begin(5)
    solver_policy = resolve_policy(policy)
    visual_context = None
    if solver_policy.visual_fidelity:
        visual_context = build_visual_context(
            frontend_trace["observations"], triplet.records, triplet.world,
            camera_ids=list(triplet.camera_ids))
    initial = None
    start_a = time.perf_counter()
    after = refiner.refine(before, asset, evidence, policy=solver_policy,
                           visual_context=visual_context)
    if alternate:
        end_a = time.perf_counter()
        second.update({key: before[key] for key in ("evidence", "input_identity", "evidence_identity")})
        second["trace"]["frontend"] = frontend_trace
        start_b = time.perf_counter()
        final = GeometryRefiner(other).refine(second, asset, evidence, policy=solver_policy,
                                              visual_context=visual_context)
        end_b = time.perf_counter()

        def compare(a, b):
            scores = [measure(net, result, asset, pre["trace"]["route"], visual_context)
                      for net, result, pre in ((baseline_model, a, before), (other, b, second))]
            return select(*scores, "P3"), [{k: x[k] for k in ("body", "environment", "missing", "px")}
                                            for x in scores]
        choice["pre"], choice["pre_scores"] = compare(before, second)
        choice["post"], choice["post_scores"] = compare(after, final)
        initial = before if choice["pre"][0] == "A" else second

        def cost(net, output, seconds, offset):
            tr = output["refiner_trace"]
            hands = [h for attempt in tr.get("all_attempt_counts", [tr["hand_candidate_counts"]])
                     for h in attempt.values()]
            budgets = list((tr.get("joint_search", {}).get("budget_summary") or tr.get("upper_budget") or {}).values())
            return dict(refine_s=seconds, regression=net.regress_invocation_count-offset[0],
                        gate=net.gate_invocation_count-offset[1],
                        decoder=net.decoder_invocation_count-offset[2],
                        ik=sum(h.get("ik_trials_total", 0) for h in hands),
                        generated=sum(h.get("generated_geometry_candidates_total", 0) for h in hands),
                        retained=sum(h.get("retained_unique_candidates_total", 0) for h in hands),
                        duplicates=sum(h["duplicate_candidates"] for h in budgets),
                        exact=sum(h["exact_checked_total"] for h in budgets),
                        unique=sum(h["unique_exact_candidates"] for h in budgets))

        arbitration = time.perf_counter() - end_b
        ca = cost(baseline_model, after, end_a-start_a, (regress_before, gate_before, decoder_before))
        cb = cost(other, final, end_b-start_b, (0, 0, 0))
        choice["cost"] = dict(shared=dict(local=local_invocations, frontend=1, backbone=1),
                              branch_A=ca, branch_B=cb, selected_branch=choice["post"][0],
                              total=dict(arbitration_s=arbitration, **{k: ca[k]+cb[k] for k in ca}))
        choice["regression_sha256"] = [_sha256(regression_checkpoint), _sha256(alternate)]
        if choice["post"][0] == "B":
            baseline_model, before, after = other, second, final
            v1_metrics = physical_metrics(before["vertices"], baseline_model.body, asset)
    refined_metrics = physical_metrics(after["vertices"], baseline_model.body, asset)
    finish(5, begun)
    invocation_stats = {
        "local_invocation_count": local_invocations,
        "regress_invocation_count": int(getattr(baseline_model, "regress_invocation_count", 0)) - regress_before,
        "gate_invocation_count": int(getattr(baseline_model, "gate_invocation_count", 0)) - gate_before,
        "decoder_invocation_count": int(getattr(baseline_model, "decoder_invocation_count", 0)) - decoder_before,
        "decoder_invocation_records": [
            dict(row) for row in getattr(baseline_model, "decoder_invocation_records", [])[records_before:]
        ],
    }

    begun = begin(6)
    asset_manifest_resolver = __import__("azimuth.core.assets", fromlist=["asset_status_manifest"]).asset_status_manifest()
    manifest_asset = {row["logical_id"]: row for row in asset_manifest_resolver["assets"]}
    trace = dict(after["refiner_trace"])
    decoder_candidate = getattr(baseline_model, "decoder_checkpoint_identity", None)
    regress_candidate = getattr(baseline_model, "regression_checkpoint_identity", None)
    gate_candidate = getattr(baseline_model, "gate_checkpoint_identity", None)
    trace["decoder_candidate"] = decoder_candidate
    trace["regression_candidate"] = regress_candidate
    trace["gate_candidate"] = gate_candidate
    trace["receipt"] = {
        "schema_version": 1,
        "course_manifest_sha256": _sha256(course_root() / "configs" / "unified_manifest.json"),
        "asset_manifest_sha256": _sha256(course_root() / "configs" / "assets_manifest.json"),
        "asset_mode": asset_mode(),
        "decoder_candidate_sha256": (decoder_candidate or {}).get("sha256"),
        "decoder_candidate_mapping_sha256": (decoder_candidate or {}).get("mapping_parameter_sha256"),
        "regression_candidate_sha256": (regress_candidate or {}).get("sha256"),
        "gate_candidate_sha256": (gate_candidate or {}).get("sha256"),
        "input_identity": identity,
        "evidence_identity": before["evidence_identity"],
        "coordinates": {
            "pose": "smplx_native_local_axis_angle_rad",
            "translation": "smplx_native_xyz_m",
            "packed": "first_22_local_axis_angle_rad_then_native_translation_m",
            "vertices_and_joints": "furniture_xyz_m",
            "furniture_from_native": "(-x,z,y)",
        },
        "npz": {"filename": "result.npz",
                "stages": {"v1_": "unified_v1", "refined_": "geometry_refiner_v2_selected"},
                "shared_faces": "smplx_neutral_indexed_topology"},
    }
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_record = {
        "run_id": run_id, "started_utc": started.isoformat(), "status": "success",
        "case": views.name, "output_dir": str(output_dir),
        "candidate": choice,
        "scene_inputs": {"views": str(views), "furniture": str(furniture)},
        "command": [sys.executable, "-B", "main.py", *sys.argv[1:]],
        "input_identity": identity,
        "asset_mode": asset_mode(),
        "model_assets": {name: {"asset_id": name, "mode": asset_mode(),
                                "path": manifest_asset[name]["standalone_path"]
                                if asset_mode() == "standalone" else manifest_asset[name]["development_path"],
                                "sha256": manifest_asset[name]["sha256"],
                                "bytes": manifest_asset[name]["bytes"]}
                         for name in sorted(asset_paths)},
        "manifest": {"path": "configs/unified_manifest.json",
                     "sha256": _sha256(course_root() / "configs" / "unified_manifest.json"),
                     "files": len(manifest["files"])},
        "module_origins": _module_origins(),
        "software": _software(), "device": "cpu",
        "threads": {"torch": torch.get_num_threads(),
                    "torch_interop": torch.get_num_interop_threads(),
                    "opencv": cv2.getNumThreads()},
        "runtime_config": runtime_config,
        "runtime_identity": runtime_identity(),
        "config_sha256": runtime_config["sha256"],
        "session_reused": reused_session,
        "stage_times_ms": {**stage_ms,
                           "refiner_reported": after.get("refiner_trace", {}).get("stage_times_ms")},
        "model_updates": 0,
        "stage_contracts": STAGE_CONTRACTS,
        "decoder_candidate": decoder_candidate,
        "regression_checkpoint": regress_candidate,
        "gate_checkpoint": gate_candidate,
        "local_checkpoint": local_identity,
        "solver_policy": trace.get("solver_policy"),
        "decision_summary": {field: trace[field] for field in
                             ("mode", "chosen", "frozen_hand_route", "applied_route")},
    }
    geometry_checks = _geometry_checks(refined_metrics)
    metrics = {
        "case": views.name,
        "current_measured": {
            "v1": v1_metrics, "refined": refined_metrics,
            "decision": {field: trace[field] for field in
                         ("mode", "chosen", "frozen_hand_route", "applied_route", "motion")},
            "geometry_checks": geometry_checks,
        },
        "historical_equivalent": {
            "status": "NOT_EVALUATED",
            "reason": "sealed baseline identity/output equivalence check is not performed by inference runtime",
        },
        "independent_score": {
            "status": "NOT_EVALUATED",
            "reason": "no independent evaluation inputs recomputed in this run",
        },
        "unmeasured": ["projection error", "reference-pose distance",
                       "physical hand contact certification", "full static balance",
                       "complete self-intersection certification"],
        "evidence_insufficient": [],
    }
    export_run(output_dir, before, after, baseline_model.body.faces, trace, run_record, metrics, initial=initial)
    generate_visualizations(views, furniture, triplet, before, after, frontend_trace,
                            output_dir, baseline_model.body.faces)
    prediction_summary = _prediction_summary(views.name, before, after, frontend_trace,
                                             trace, run_record, metrics, asset,
                                             invocation_stats=invocation_stats,
                                             local_checkpoint_identity=local_identity,
                                             regress_checkpoint_identity=regress_candidate,
                                             gate_checkpoint_identity=gate_candidate)
    _save_json(output_dir / "prediction_summary.json", prediction_summary)
    if write_report:
        summary = {
            "schema_version": 1, "status": "success", "denominator": 1, "completed": 1,
            "cases": {views.name: _case_summary(views.name, run_record, trace, metrics, prediction_summary)},
            "historical_equivalent": {"status": "NOT_EVALUATED"},
        }
        _save_json(output_dir / "summary.json", summary)
        generate_report(output_dir, {views.name: output_dir}, single_case=True)
    finish(6, begun)
    return output_dir


def run_demo(cases, output_root=None, *, camera_ids=None, config_path=None, write_report=True,
             policy=None, decoder_checkpoint=None, local_checkpoint=None,
             regression_checkpoint=None, gate_checkpoint=None, allow_diagnostic_checkpoint=False):
    from .core.assets import course_root
    if output_root is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_root = course_root() / "results" / f"demo-all-{stamp}"
    output_root = validate_output_path(output_root)
    runtime_config = apply_runtime_config(config_path)
    output_root.mkdir(parents=True, exist_ok=False)
    session = create_session(decoder_checkpoint=decoder_checkpoint,
                             local_checkpoint=local_checkpoint,
                             regression_checkpoint=regression_checkpoint,
                             gate_checkpoint=gate_checkpoint,
                             allow_diagnostic_checkpoint=allow_diagnostic_checkpoint)
    case_dirs = {}
    summary_cases = {}
    failures = {}
    for case in cases:
        views = course_root() / "examples" / "cases" / case
        furniture = course_root() / "examples" / "furniture" / "armchair_high" / "furniture.json"
        case_dir = output_root / case
        try:
            run_case(views, furniture, case_dir, camera_ids=camera_ids,
                     config_path=config_path, session=session, write_report=False, policy=policy,
                     decoder_checkpoint=decoder_checkpoint, local_checkpoint=local_checkpoint,
                     regression_checkpoint=regression_checkpoint, gate_checkpoint=gate_checkpoint,
                             allow_diagnostic_checkpoint=allow_diagnostic_checkpoint)
            case_dirs[case] = case_dir
            decision = json.loads((case_dir / "decision.json").read_text(encoding="utf-8"))
            metrics = json.loads((case_dir / "metrics.json").read_text(encoding="utf-8"))
            run_record = json.loads((case_dir / "run.json").read_text(encoding="utf-8"))
            summary = json.loads((case_dir / "prediction_summary.json").read_text(encoding="utf-8"))
            summary_cases[case] = _case_summary(case, run_record, decision, metrics, summary)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            failures[case] = reason
            case_dir.mkdir(parents=True, exist_ok=True)
            failure_record = {
                "status": "failed", "case": case, "failure_reason": reason,
                "denominator": 1, "model_updates": 0,
                "computation_status": "failed", "evaluation_status": "NOT_EVALUATED",
            }
            (case_dir / "failure.json").write_text(
                json.dumps(failure_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                errors="strict")
            if not (case_dir / "run.json").exists():
                (case_dir / "run.json").write_text(
                    json.dumps(failure_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if not (case_dir / "metrics.json").exists():
                (case_dir / "metrics.json").write_text(json.dumps({
                    "case": case, "failure_reason": reason, "current_measured": {},
                    "historical_equivalent": {"status": "NOT_EVALUATED"},
                    "independent_score": {"status": "NOT_EVALUATED"},
                    "evidence_insufficient": [reason],
                }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            summary_cases[case] = {
                "case": case, "computation_status": "failed", "success": False,
                "failure_reason": reason, "refinement_applied": None,
            }
            case_dirs[case] = case_dir
            print(f"case failed: {case}: {reason}", file=sys.stderr, flush=True)
    completed = sum(1 for value in summary_cases.values() if value.get("success"))
    summary = {
        "schema_version": 1, "status": "complete" if completed == len(cases) else "partial",
        "denominator": len(cases), "completed": completed,
        "cases": summary_cases,
        "failures": failures,
        "runtime_config": runtime_config,
        "session_initialized_once": True,
        "decoder_candidate": getattr(session.get("baseline_model"), "decoder_checkpoint_identity", None),
        "regression_checkpoint": getattr(session.get("baseline_model"), "regression_checkpoint_identity", None),
        "gate_checkpoint": getattr(session.get("baseline_model"), "gate_checkpoint_identity", None),
        "solver_policy": resolve_policy(policy).to_dict(),
        "historical_equivalent": {"status": "NOT_EVALUATED"},
        "stage_contracts": STAGE_CONTRACTS,
    }
    _save_json(output_root / "summary.json", summary)
    if write_report:
        generate_report(output_root, case_dirs)
    return output_root
