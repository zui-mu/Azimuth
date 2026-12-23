"""Course-6.1 historical diagnostics helpers (explicitly configured research mode).

Formal course inference does not import this module. Historical diagnostics
require explicit paths (arguments or AZIMUTH_HISTORY_* environment variables);
no machine-specific absolute path or sealed audit directory is embedded.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from azimuth.prediction.unified._core.contact_data import load_inputs, read_triplet
from azimuth.prediction.unified.evidence_contract import input_identity, validate_evidence
from azimuth.solver.policy import resolve_policy

SIDES = ("left", "right")
WRISTS = (20, 21)
ELBOWS = (18, 19)
ARM_JOINTS = ((16, 18, 20), (17, 19, 21))
ENV_PROJECT_ROOT = "AZIMUTH_HISTORY_PROJECT_ROOT"
ENV_INFERENCE_ROOT = "AZIMUTH_HISTORY_INFERENCE_ROOT"
ENV_SCORER = "AZIMUTH_HISTORY_SCORER"
ENV_MANIFEST = "AZIMUTH_HISTORY_MANIFEST"


def _explicit_path(value, env_name, label, *, required=True):
    raw = value if value is not None else os.environ.get(env_name)
    if raw is None or str(raw).strip() == "":
        if required:
            raise FileNotFoundError(
                f"Historical diagnostics require explicit {label} (argument or {env_name})")
        return None
    return Path(raw).expanduser().resolve()


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def unpack_body_output(model, pose, translation):
    """Call BodyModel and enforce the (vertices, joints) return contract."""
    outputs = model.body(pose, translation)
    if not isinstance(outputs, tuple) or len(outputs) != 2:
        raise ValueError("BodyModel must return (vertices, joints)")
    vertices, joints = outputs
    if tuple(vertices.shape) != (10475, 3):
        raise ValueError(f"Expected body vertices (10475,3), got {tuple(vertices.shape)}")
    if tuple(joints.shape) != (55, 3):
        raise ValueError(f"Expected body joints (55,3), got {tuple(joints.shape)}")
    return vertices, joints


def arm_joint_max_per_side(output_pose, input_pose):
    """Maximum joint angle change per arm using the actual left/right arm indices."""
    def angle(actual, reference):
        from azimuth.prediction.unified._core.body import axis_angle_to_matrix
        relative = axis_angle_to_matrix(reference).transpose(-1, -2) @ axis_angle_to_matrix(actual)
        cosine = ((relative.diagonal(dim1=-1, dim2=-2).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
        return torch.rad2deg(cosine.acos())
    values = []
    for indices in ARM_JOINTS:
        idx = list(indices)
        values.append(float(angle(output_pose[idx], input_pose[idx]).max()))
    return values


def mapping_state_sha256(decoder):
    state = decoder.state_dict()
    digest = hashlib.sha256()
    keys = sorted(key for key in state if key.startswith("mapping."))
    for key in keys:
        digest.update(key.encode("utf-8"))
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def course61_source_identity(course_root=None):
    course = (Path(course_root).resolve() if course_root is not None
              else Path(__file__).resolve().parents[3])
    files = [
        "main.py",
        "src/azimuth/pipeline.py",
        "src/azimuth/prediction/unified/runtime.py",
        "src/azimuth/prediction/unified/_core/forward_rail.py",
        "src/azimuth/prediction/unified/_core/wrist_decoder.py",
        "src/azimuth/prediction/unified/_core/mirror_decoder.py",
        "src/azimuth/prediction/unified/_core/wrist_targets.py",
        "src/azimuth/solver/refiner/geometry_refiner.py",
        "src/azimuth/solver/refiner/upper_refiner.py",
        "src/azimuth/solver/refiner/lower_refiner.py",
        "src/azimuth/solver/policy.py",
        "src/azimuth/diagnostics/course61.py",
        "training/decoder_finetune.py",
    ]
    return {rel: sha256_file(course / rel) for rel in files}


def load_scoring_class(scorer_path=None):
    """Load an explicitly supplied historical scoring adapter (read-only)."""
    path = _explicit_path(scorer_path, ENV_SCORER, "historical scorer path")
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("_course61_scoring", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ScoringEnv


def scorer_identity(scorer_path=None, declared_path=None):
    actual = _explicit_path(scorer_path, ENV_SCORER, "historical scorer path")
    declared = _explicit_path(declared_path, "AZIMUTH_HISTORY_DECLARED_SCORER",
                              "declared historical scorer path", required=False)
    return {
        "actual_path": str(actual),
        "actual_sha256": sha256_file(actual),
        "declared_course6_path": str(declared) if declared is not None else None,
        "declared_course6_exists": bool(declared is not None and declared.is_file()),
        "matches_declared_path": bool(declared is not None and actual.resolve() == declared.resolve()),
    }


def load_manifest_map(manifest_path=None):
    path = _explicit_path(manifest_path, ENV_MANIFEST, "historical training manifest")
    payload = read_json(path)
    rows = payload["rows"] if isinstance(payload, dict) else payload
    return {row["id"]: row for row in rows}


def _tensor_digest(mapping):
    digest = hashlib.sha256()
    for key in sorted(mapping):
        value = mapping[key]
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous()
            digest.update(key.encode("utf-8"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(str(tuple(array.shape)).encode("ascii"))
            digest.update(array.numpy().tobytes())
        else:
            digest.update(key.encode("utf-8"))
            digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def load_inference_case(split, index, *, inference_root=None, verify_inputs=True,
                        project_root=None, manifest_path=None):
    """Load RGB/cameras/furniture/evidence only; reference/scoring data is not read."""
    root = _explicit_path(inference_root, ENV_INFERENCE_ROOT, "historical inference root")
    record_path = root / split / f"{int(index):03d}.pt"
    record = torch.load(record_path, weights_only=False, map_location="cpu")
    meta = record["meta"]
    views, furniture = Path(meta["views"]), Path(meta["furniture"])
    camera_ids = tuple(meta["camera_ids"])
    triplet = read_triplet(views, furniture, camera_ids=camera_ids)
    images, cameras = load_inputs(triplet)
    if tuple(images.shape) != (3, 3, 120, 160) or images.dtype != torch.uint8:
        raise ValueError(f"Unexpected RGB tensor shape/dtype: {tuple(images.shape)} {images.dtype}")
    if tuple(cameras.shape) != (3, 16) or cameras.dtype != torch.float32:
        raise ValueError("Unexpected camera feature tensor")
    evidence = record["evidence"]
    validate_evidence(evidence)
    checks = {
        "views_match": views.resolve() == Path(meta["views"]).resolve(),
        "furniture_match": furniture.resolve() == Path(meta["furniture"]).resolve(),
        "camera_ids": list(camera_ids),
        "camera_rows": [row["id"] for row in triplet.records],
    }
    if verify_inputs:
        manifest_file = _explicit_path(manifest_path, ENV_MANIFEST,
                                       "historical training manifest", required=False)
        project = _explicit_path(project_root, ENV_PROJECT_ROOT,
                                 "historical project root", required=False)
        if manifest_file is not None and project is not None:
            manifest = load_manifest_map(manifest_file)
            row = manifest.get(meta["case"])
            if row is not None:
                if row["views"] != Path(meta["views"]).resolve().relative_to(project).as_posix():
                    raise ValueError("Manifest views identity differs from inference cache metadata")
                for rel, expected in row.get("image_sha256", {}).items():
                    if sha256_file(views / rel) != expected:
                        raise ValueError(f"RGB input hash mismatch for {meta['case']}: {rel}")
                if sha256_file(views / "cameras.json") != row["cameras_sha256"]:
                    raise ValueError(f"Camera hash mismatch for {meta['case']}")
                registration = views / "registration.json"
                if registration.is_file():
                    if sha256_file(registration) != row["registration_sha256"]:
                        raise ValueError(f"Registration hash mismatch for {meta['case']}")
                checks["manifest_identity_verified"] = True
            else:
                checks["manifest_identity_verified"] = "case_not_in_synthetic_manifest"
        else:
            checks["manifest_identity_verified"] = "not_configured"
    identity = input_identity(triplet)
    evidence_digest = _tensor_digest(evidence)
    return {
        "split": split, "index": int(index), "meta": meta, "case": meta["case"],
        "views": views, "furniture": furniture, "asset": triplet.asset,
        "camera_ids": camera_ids, "images": images, "cameras": cameras,
        "evidence": evidence, "visual_context": record.get("visual_context"),
        "observations": record.get("observations"),
        "input_identity": identity, "evidence_digest": evidence_digest,
        "input_checks": checks, "cached_route": record.get("route"),
        "cached_arrays": record.get("arrays"), "cached_diagnostic": record.get("diagnostic"),
        "cache_path": str(record_path), "cache_sha256": sha256_file(record_path),
    }


def case_uid(case, project_root=None):
    views = Path(case["meta"]["views"]).resolve()
    project = _explicit_path(project_root, ENV_PROJECT_ROOT,
                             "historical project root", required=False)
    if project is not None and views.is_relative_to(project):
        views_rel = views.relative_to(project).as_posix()
    else:
        views_rel = views.as_posix()
    return f"{case['case']}::{views_rel}"


def _array_summary(arrays):
    return {
        "pose": arrays["pose"].detach().cpu().numpy().astype(np.float32),
        "translation": arrays["translation"].detach().cpu().numpy().astype(np.float32),
        "packed": arrays["packed"].detach().cpu().numpy().astype(np.float32),
        "vertices": arrays["vertices"].detach().cpu().numpy().astype(np.float32),
        "joints": arrays["joints"].detach().cpu().numpy().astype(np.float32),
    }


def attach_refined_to_records(records, refined_wrist, refined_elbow):
    output = []
    for record in records:
        clone = dict(record)
        clone["refined_wrist_m"] = [[float(v) for v in row] for row in np.asarray(refined_wrist).tolist()]
        clone["refined_elbow_m"] = [[float(v) for v in row] for row in np.asarray(refined_elbow).tolist()]
        output.append(clone)
    return output


def decompose_stage_record(record):
    """Vector decomposition of reached wrist relative to stage-2 wrist."""
    stage2 = np.asarray(record["stage2_wrist_m"], dtype=float)
    goal = np.asarray(record["goal_m"], dtype=float)
    supported = np.asarray(record["supported_goal_m"], dtype=float)
    avoidance = np.asarray(record["rail_avoidance_m"], dtype=float)
    thigh = np.asarray(record["thigh_raise_m"], dtype=float)
    ik_target = np.asarray(record["ik_target_m"], dtype=float)
    reached = np.asarray(record["reached_m"], dtype=float)
    total = reached - stage2
    delta = goal - stage2
    contact = supported - goal
    avoid = avoidance + np.stack((np.zeros(2), np.zeros(2), thigh), axis=-1)
    ik_res = reached - ik_target
    rows = {}
    for i, side in enumerate(SIDES):
        rows[side] = {
            "total_shift_from_stage2_mm": float(np.linalg.norm(total[i]) * 1000.0),
            "decoder_goal_shift_mm": float(np.linalg.norm(delta[i]) * 1000.0),
            "contact_surface_correction_mm": float(np.linalg.norm(contact[i]) * 1000.0),
            "avoidance_correction_mm": float(np.linalg.norm(avoid[i]) * 1000.0),
            "rail_avoidance_mm": float(np.linalg.norm(avoidance[i]) * 1000.0),
            "thigh_avoidance_mm": float(abs(thigh[i]) * 1000.0),
            "ik_residual_mm": float(np.linalg.norm(ik_res[i]) * 1000.0),
            "reached_vs_goal_mm": float(np.linalg.norm(reached[i] - goal[i]) * 1000.0),
            "reached_vs_stage2_mm": float(np.linalg.norm(total[i]) * 1000.0),
            "decomposition_vector_residual_mm": float(np.linalg.norm(
                total[i] - delta[i] - contact[i] - avoid[i] - ik_res[i]) * 1000.0),
            "delta_m": delta[i].tolist(), "contact_m": contact[i].tolist(),
            "avoidance_m": avoid[i].tolist(), "ik_residual_vector_m": ik_res[i].tolist(),
            "total_m": total[i].tolist(),
        }
    return rows


def run_real_candidate(model, case, policy_name, *, origin="course61_eval"):
    """Use UnifiedV1.predict_tensors (real RGB/camera/CAD evidence path) then GeometryRefiner."""
    from azimuth.solver.refiner.geometry_refiner import GeometryRefiner
    policy = resolve_policy(policy_name)
    before_records_count = len(model.decoder_stage_records)
    started = time.perf_counter()
    before = model.predict_tensors(case["images"], case["cameras"], case["asset"], case["evidence"])
    initial_records = list(model.decoder_stage_records[before_records_count:])
    before_vertex_check = tuple(before["vertices"].shape) == (10475, 3) and tuple(before["joints"].shape) == (55, 3)
    if not before_vertex_check:
        raise ValueError("Real runtime did not return body vertices (10475,3) and joints (55,3)")
    refiner = GeometryRefiner(model)
    after = refiner.refine(before, case["asset"], case["evidence"], policy=policy,
                           visual_context=case["visual_context"])
    all_records = list(model.decoder_stage_records[before_records_count:])
    refined_wrist = after["joints"][[20, 21]].detach().cpu().numpy()
    refined_elbow = after["joints"][[18, 19]].detach().cpu().numpy()
    records = attach_refined_to_records(all_records, refined_wrist, refined_elbow)
    decomposition = [dict(origin=record["origin"], call_index=record["call_index"],
                          **decompose_stage_record(record)) for record in records]
    trace = after.get("refiner_trace", {})
    after_vertex_check = tuple(after["vertices"].shape) == (10475, 3) and tuple(after["joints"].shape) == (55, 3)
    if not after_vertex_check:
        raise ValueError("Refined result did not preserve body contract")
    return {
        "case": case["case"], "case_uid": case_uid(case), "split": case["split"], "index": case["index"],
        "input_identity": case["input_identity"], "evidence_digest": case["evidence_digest"],
        "input_checks": case["input_checks"],
        "solver_policy": policy.to_dict(), "solver_name": policy.name,
        "model_identity": model.decoder_checkpoint_identity,
        "mapping_sha256": (model.decoder_checkpoint_identity.get("mapping_parameter_sha256")
                           or mapping_state_sha256(model.decoder)),
        "before": {
            "pose": before["pose"].detach().cpu().numpy().astype(np.float32),
            "translation": before["translation"].detach().cpu().numpy().astype(np.float32),
            "packed": before["packed"].detach().cpu().numpy().astype(np.float32),
            "vertices": before["vertices"].detach().cpu().numpy().astype(np.float32),
            "joints": before["joints"].detach().cpu().numpy().astype(np.float32),
            "route": list(before["trace"]["route"]),
            "active": list(before["trace"]["active"]),
            "gate": before["trace"].get("gate"),
            "has_rails": bool(before["trace"].get("has_rails")),
            "decoder_candidate": before["trace"].get("decoder_candidate"),
        },
        "after": {
            "pose": after["pose"].detach().cpu().numpy().astype(np.float32),
            "translation": after["translation"].detach().cpu().numpy().astype(np.float32),
            "packed": after["packed"].detach().cpu().numpy().astype(np.float32),
            "vertices": after["vertices"].detach().cpu().numpy().astype(np.float32),
            "joints": after["joints"].detach().cpu().numpy().astype(np.float32),
            "chosen": trace.get("chosen"), "applied_route": trace.get("applied_route"),
            "frozen_hand_route": trace.get("frozen_hand_route"),
            "refiner_trace": trace,
        },
        "decoder_stage_records": records, "stage_decomposition": decomposition,
        "initial_decoder_calls": len(initial_records),
        "refiner_decoder_calls": max(0, len(all_records) - len(initial_records)),
        "invocation_records": list(model.decoder_invocation_records),
        "cache_vs_real": {
            "cached_route": case.get("cached_route"), "real_route": list(before["trace"]["route"]),
            "cached_v1_pose_max_abs_m": (float(np.max(np.abs(
                case["cached_arrays"]["pose"].numpy() - before["pose"].numpy())))
                if case.get("cached_arrays") is not None else None),
            "cached_v1_translation_max_abs_m": (float(np.max(np.abs(
                case["cached_arrays"]["translation"].numpy() - before["translation"].numpy())))
                if case.get("cached_arrays") is not None else None),
            "cached_stage2_pose_max_abs_rad": (float(np.max(np.abs(
                case["cached_diagnostic"]["upper"]["final_pose"][0].numpy()
                - before["trace"]["diagnostic"]["upper"]["final_pose"][0].numpy())))
                if case.get("cached_diagnostic") is not None else None),
        },
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
    }


def save_inference_output(path, payload):
    """Save real-prediction output without scoring/reference fields; write-once semantics."""
    path = Path(path)
    if path.is_file():
        raise FileExistsError(f"Refusing to overwrite sealed inference output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return sha256_file(path)


def binding_fields(result, *, scorer_sha, source_identity, input_identity_expected=None):
    """Identity binding required for full evaluation records."""
    return {
        "case_uid": result["case_uid"], "split": result["split"], "index": result["index"],
        "candidate_sha256": result["model_identity"].get("sha256"),
        "model_mapping_sha256": result["mapping_sha256"],
        "solver_policy": result["solver_name"],
        "solver_config_sha256": canonical_sha(result["solver_policy"]),
        "input_identity": result["input_identity"],
        "scorer_sha256": scorer_sha,
        "source_identity": source_identity,
    }


def validate_binding(record, expected):
    diffs = {}
    if not record.get("case_uid"):
        diffs["case_uid"] = {"record": record.get("case_uid"), "expected": "required"}
    for key in ("case_uid", "split", "candidate_sha256", "model_mapping_sha256",
                "solver_policy", "solver_config_sha256", "scorer_sha256"):
        if key in expected and record.get(key) != expected.get(key):
            diffs[key] = {"record": record.get(key), "expected": expected.get(key)}
    if "input_identity" in expected:
        if canonical_sha(record.get("input_identity")) != canonical_sha(expected["input_identity"]):
            diffs["input_identity"] = {"record": record.get("input_identity"),
                                       "expected": expected["input_identity"]}
    if "source_identity" in expected:
        if canonical_sha(record.get("source_identity")) != canonical_sha(expected["source_identity"]):
            diffs["source_identity"] = "mismatch"
    if diffs:
        raise ValueError(f"Evaluation binding mismatch: {diffs}")
    return True


class EvaluationStore:
    """Separate immutable full evaluation, local rerun, review and cache dirs."""

    def __init__(self, root):
        self.root = Path(root)
        self.full = self.root / "evaluations" / "full"
        self.local = self.root / "evaluations" / "local"
        self.review = self.root / "review"
        self.cache = self.root / "work" / "partial_cache"
        for path in (self.full, self.local, self.review, self.cache):
            path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _atomic_write(path, data):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(path.suffix + f".{time.time_ns()}.partial")
        pending.write_bytes(data)
        pending.replace(path)

    def write_full(self, split, label, rows, *, expected_indices, metadata):
        """Finalize a complete evaluation; refuse overwrite/incomplete/duplicate/extra rows."""
        target = self.full / split / label
        manifest_path = target / "manifest.json"
        if manifest_path.is_file():
            raise FileExistsError(f"Complete evaluation already exists: {manifest_path}")
        target.mkdir(parents=True, exist_ok=True)
        indices = [int(row["index"]) for row in rows]
        expected = [int(i) for i in expected_indices]
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate indices in full evaluation: {split}/{label}")
        if set(indices) != set(expected) or len(indices) != len(expected):
            missing = sorted(set(expected) - set(indices))
            extra = sorted(set(indices) - set(expected))
            raise ValueError(f"Incomplete/extra full evaluation {split}/{label}: missing={missing}, extra={extra}")
        case_hashes = {}
        binding_sha = hashlib.sha256()
        for row in sorted(rows, key=lambda r: int(r["index"])):
            validate_binding(row, metadata["expected_binding"])
            name = f"{int(row['index']):03d}.json"
            payload = json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
            self._atomic_write(target / name, payload + b"\n")
            case_hashes[name] = hashlib.sha256(payload + b"\n").hexdigest()
            binding_sha.update((name + ":" + hashlib.sha256(payload + b"\n").hexdigest()).encode())
        manifest = {
            "schema": "course61_full_evaluation_manifest_v1",
            "split": split, "label": label, "denominator": len(expected),
            "indices": expected, "rows": len(rows),
            "metadata": metadata,
            "case_sha256": case_hashes,
            "result_set_sha256": binding_sha.hexdigest(),
        }
        manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False, default=str).encode() + b"\n"
        self._atomic_write(manifest_path, manifest_bytes)
        return {"path": str(manifest_path), "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "result_set_sha256": manifest["result_set_sha256"], "rows": len(rows), "denominator": len(expected)}

    def write_local(self, split, label, row, metadata):
        """Write partial/local rerun under a separate tree; never touches full evaluation."""
        name = f"{int(row['index']):03d}_{time.time_ns()}.json"
        path = self.local / split / label / name
        payload = json.dumps({"kind": "local_rerun", "row": row, "metadata": metadata},
                             indent=2, ensure_ascii=False, allow_nan=False, default=str).encode() + b"\n"
        self._atomic_write(path, payload)
        return {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}

    def write_review(self, name, payload):
        path = self.review / name
        if isinstance(payload, bytes):
            data = payload
        else:
            data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=str).encode() + b"\n"
        self._atomic_write(path, data)
        return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}

    def write_partial_cache(self, name, payload):
        path = self.cache / name
        data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=str).encode() + b"\n"
        self._atomic_write(path, data)
        return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}

    def verify_full(self, split, label, expected_indices, expected_binding=None):
        manifest_path = self.full / split / label / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = read_json(manifest_path)
        if manifest["split"] != split or manifest["label"] != label:
            raise ValueError("Full manifest split/label mismatch")
        if sorted(int(x) for x in manifest["indices"]) != sorted(int(x) for x in expected_indices):
            raise ValueError("Full manifest denominator mismatch")
        if manifest["rows"] != len(expected_indices) or manifest["denominator"] != len(expected_indices):
            raise ValueError("Full manifest row/denominator mismatch")
        hasher = hashlib.sha256()
        for name in sorted(manifest["case_sha256"]):
            path = manifest_path.parent / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing full case file: {path}")
            sha = sha256_file(path)
            if sha != manifest["case_sha256"][name]:
                raise ValueError(f"Case file hash mismatch: {path}")
            hasher.update((name + ":" + sha).encode())
            row = read_json(path)
            if expected_binding is not None:
                validate_binding(row, expected_binding)
        if hasher.hexdigest() != manifest["result_set_sha256"]:
            raise ValueError("Result set SHA mismatch")
        return {"passed": True, "manifest_sha256": sha256_file(manifest_path),
                "result_set_sha256": manifest["result_set_sha256"], "rows": manifest["rows"]}
