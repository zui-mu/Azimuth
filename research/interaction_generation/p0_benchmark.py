"""Replay the 66 locked P0 coarse-pose inputs against the original verifier."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "outputs/local_audit"
P05_PREFIX = "p0_5-coarse-upper-refiner-"
EXP1 = AUDIT / "exp1-mv-coarse-to-nodeb-20261128T061815Z"
EXP2 = AUDIT / "exp2-ai-noise-stress-bench-20261128T064105Z"
EXP3 = AUDIT / "exp3-decision-matrix-20261128T070852Z"
PROBE_GROUPS = {
    "exp2-1deg": ("probe-narrow", 1, 0),
    "exp2-2deg": ("probe-narrow", 2, 0),
    "exp2-5deg": ("probe", 5, 0),
    "exp2-5deg-30mm": ("probe", 5, 30),
}
TIER0 = "exp3-tier0-equal-c"
HISTORICAL = "exp3-historical-c"
HISTORY_IDS = ("fresh_lap", "fresh_rest", "test_high")
OPTIONS = ("allow_joint_folds", "allow_intrinsic_toes", "allow_thigh_contacts")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "IGL_NUM_THREADS")
_WORKER_CACHE = {}


def _require(condition, context):
    if not condition:
        raise ValueError(f"P0 receipt mismatch: {context}")


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _canonical_sha(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _array_hashes(q, t):
    q_bytes = np.asarray(q, dtype="<f4").tobytes()
    t_bytes = np.asarray(t, dtype="<f4").tobytes()
    return dict(q=sha256(q_bytes).hexdigest(), t=sha256(t_bytes).hexdigest(),
                q_t=sha256(q_bytes + t_bytes).hexdigest())


def _arrays(q, t):
    q, t = np.asarray(q, dtype=np.float32), np.asarray(t, dtype=np.float32)
    if q.shape != (55, 3) or t.shape != (3,) or not (np.isfinite(q).all() and np.isfinite(t).all()):
        raise ValueError("Expected finite native SMPL-X q[55,3] and t[3].")
    return q, t


class Inputs:
    """Track and recheck every historical file opened by the loader."""

    def __init__(self):
        self.hashes = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        if path not in self.hashes:
            self.hashes[path] = _file_sha(path)
        if expected is not None:
            _require(self.hashes[path] == expected, path)
        return path

    def read(self, path, expected=None):
        return json.loads(self.bind(path, expected).read_text(encoding="utf-8-sig"))

    def verify_unchanged(self):
        for path, digest in self.hashes.items():
            _require(_file_sha(path) == digest, f"changed during replay: {path}")


def _case(inputs, row, contacts):
    from .geometry import OriginalMesh
    from .node_b import read_triangular_obj

    case_id = row["id"]
    options = row["verifier_options"]
    _require(set(options) == set(OPTIONS) and all(type(v) is bool for v in options.values()), case_id)
    cad_path = inputs.bind(row["cad_obj"], row["cad_sha256"])
    cad = OriginalMesh(*read_triangular_obj(cad_path), row["regions"])
    _require(cad.sha256 == row["cad_array_sha256"] and cad.closed, f"{case_id} original CAD")
    _require(bool(contacts) and all(edge["samples"] for edge in contacts), f"{case_id} resolved sample indices")
    return dict(case_id=case_id, family=row["family"], cad_obj=str(cad_path),
                cad_sha256=row["cad_sha256"], cad_array_sha256=cad.sha256,
                cad_min_z_m=float(cad.vertices[:, 2].min()), regions=row["regions"],
                regions_sha256=_canonical_sha(row["regions"]), contacts=contacts,
                contacts_sha256=_canonical_sha(contacts), verifier_options=options)


def _probe_pose(case_id, q, t, direction, lock, pose_deg, root_mm):
    from scipy.spatial.transform import Rotation

    # Match EXP2's case-keyed PCG64 seed and right-composed native SO(3) noise.
    joint_ids = np.asarray(lock["observed_joint_ids"])
    seed = sha256(f"{lock['seed']}:{case_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
    joint = rng.normal(size=(len(joint_ids), 3))
    joint[np.isin(joint_ids, (4, 5)), 1:] = 0
    joint /= np.sqrt(np.mean(np.sum(joint * joint, axis=1)))
    root = rng.normal(size=3)
    root /= np.linalg.norm(root)
    _require(np.array_equal(joint, direction["pose_tangent"]) and
             np.array_equal(root, direction["root_native_unit"]), f"{case_id} EXP2 perturbation direction")
    perturbed = q.copy()
    perturbed[joint_ids] = (Rotation.from_rotvec(q[joint_ids]) *
                            Rotation.from_rotvec(joint * np.deg2rad(pose_deg))).as_rotvec()
    translated = (t + root * (root_mm / 1000)).astype(np.float32) if root_mm else t
    return perturbed, translated


def _probe_trials(inputs, rows, references, verification, model):
    for directory in ("probe-narrow", "probe"):
        base = EXP2 / directory
        generated = verification["generated_files"] if directory == "probe-narrow" else verification["inputs"]
        summary = inputs.read(base / "summary.json", generated[f"{directory}/summary.json"])
        if directory == "probe-narrow":
            protocol = inputs.read(base / "protocol.json", summary["protocol_sha256"])
            for name in ("runner", "primary_lock"):
                inputs.bind(protocol["paths"][name], protocol["sha256"][name])
        else:
            protocol = inputs.read(base / "definition.json")
        groups = [(name, deg, mm) for name, (folder, deg, mm) in PROBE_GROUPS.items()
                  if folder == directory]
        locks = {}
        for shard in range(4):
            prefix = "verified-shard" if directory == "probe" else "shard"
            folder = base / f"{prefix}-{shard}"
            lock = inputs.read(folder / "lock.json")
            done = inputs.read(folder / "done.json")
            _require(lock["model_sha256"] == model and lock["corpus_sha256"] == inputs.hashes[EXP2 / "corpus.json"]
                     and lock["threads"] == 1 and lock["max_starts"] == 1
                     and lock["max_iterations"] == 28 and lock["seed"] == protocol["seed"]
                     and lock["observed_joint_ids"] == protocol["observed_joint_ids"]
                     and lock["case_indices"] == list(range(shard, 12, 4))
                     and done["inputs_unchanged"], folder)
            locks[shard] = folder, lock, done
        for name, deg, mm in groups:
            group = []
            for index, row in enumerate(rows):
                case_id = row["id"]
                folder, lock, done = locks[index % 4]
                path = folder / f"case_{index:02d}.json"
                case = inputs.read(path)
                receipt, = (item for item in done["cases"] if item["index"] == index)
                _require(receipt["artifact"] == path.name and receipt["id"] == case_id
                         and receipt["reference_status"] == "pass" and receipt["trials"] == len(case["trials"])
                         and case["id"] == case_id and case["index"] == index and case["family"] == row["family"]
                         and all(case[k] == row[k] for k in ("reference_sha256", "cad_sha256", "verifier_options")),
                         path)
                rq, rt, betas = references[case_id]
                _require(all(np.array_equal(a, np.asarray(case["reference"][k], dtype=np.float32))
                             for a, k in zip((rq, rt, betas), ("q", "t", "betas"), strict=True)), path)
                trial, = (x for x in case["trials"] if (x["perturbation"]["requested_pose_rms_deg"],
                                                       x["perturbation"]["requested_root_mm"]) == (deg, mm))
                raw = trial["raw"]
                q, t = _arrays(raw["q"], raw["t"])
                q2, t2 = _probe_pose(case_id, rq, rt, case["direction"], lock, deg, mm)
                _require(_array_hashes(q, t) == _array_hashes(q2, t2)
                         and np.array_equal(betas, np.asarray(raw["betas"], dtype=np.float32))
                         and trial["contacts"] == row["contacts"] and trial["max_starts"] == 1
                         and not trial["contact_inference"] and raw["status"] == raw["report"]["status"], path)
                group.append(dict(**_case(inputs, row, trial["contacts"]), id=f"{name}/{case_id}", cohort=name,
                                  q=q, t=t, betas=betas, coarse_path=str(path), coarse_file_sha256=inputs.hashes[path],
                                  coarse_sha256=_array_hashes(q, t)["q_t"], coarse_arrays_sha256=_array_hashes(q, t),
                                  reference_pose=row["reference_pose"], reference_sha256=row["reference_sha256"],
                                  baseline_raw=raw["report"], archived_metrics=raw["metrics"],
                                  observed_joint_ids=lock["observed_joint_ids"], perturbation=trial["perturbation"],
                                  baselines={mode: method["final"]["report"]["status"] if method["accepted"] else "fail"
                                             for mode, method in trial["methods"].items()}))
            expected, = (x for x in summary["by_condition"] if (x["pose_deg"], x["root_mm"]) == (deg, mm))
            _require(len(group) == expected["paired_trials"] == 12
                     and sum(x["baseline_raw"]["status"] == "fail" for x in group) == expected["raw_invalid"], name)
            for mode, counts in expected["methods"].items():
                _require(sum(x["baselines"][mode] == "pass" for x in group) == counts["accepted"] and
                         sum(x["baselines"][mode] == "pass" and x["baseline_raw"]["status"] == "fail"
                             for x in group) == counts["rescued"], f"{name} {mode}")
            yield from group


def _historical_cases(inputs):
    verified = inputs.read(EXP1 / "verification.json")
    receipt = inputs.read(EXP1 / "renders/render_receipt.json", verified["render_receipt_sha256"])
    entry, = (x for x in receipt["matrix_sources"] if Path(x["path"]).name == "sources.json")
    sources = inputs.read(EXP1 / "matrix/sources.json", entry["sha256"])
    argv = sources["repro"]
    task3, bridge = (Path(argv[argv.index(flag) + 1]) for flag in ("--task3", "--bridge"))
    hashes = {Path(p).resolve(): digest for p, digest in sources["historical_input_sha256"].items()}
    _require(set(sources["cases"]) == set(HISTORY_IDS) and sources["config"]["allow_thigh_touch"], "EXP1 cohort")
    for case_id in HISTORY_IDS:
        entry = sources["cases"][case_id]
        path = (task3 / "six-inputs" / f"{case_id}.json").resolve()
        case = inputs.read(path, hashes[path])
        cad_path = Path(entry["cad"]).resolve()
        _require(case["id"] == case_id and Path(case["cad"]).resolve() == cad_path
                 and case["coordinate_frame"] == "ground_normalized_furniture_xyz_m"
                 and hashes[cad_path] == case["cad_sha256"], path)
        hh_path = (bridge / case_id / "HH" / "sketch.json").resolve()
        inputs.bind(hh_path, hashes[hh_path])
        images = [Path(entry["images"][key]).resolve() for key in entry["camera_order"]]
        yield case_id, case | dict(family="armchair", cad_obj=str(cad_path),
                            verifier_options=dict.fromkeys(OPTIONS, True), betas=[0.] * 10,
                            hh=str(hh_path), rgb_sha256=[hashes[p] for p in images], images=images)


def _exp3_trials(inputs, rows, model, exp2_verified):
    from .body import load_shape_pose
    from .sketch import load_sketch
    from .solver import resolve_observation

    verified = inputs.read(EXP3 / "verification.json")
    metrics = inputs.read(EXP3 / "metrics.json", verified["artifacts"]["metrics.json"])
    metrics_hashes = {Path(name).resolve(): digest for name, digest in metrics["inputs"].items()}
    summary_path = EXP3 / "backend/summary.json"
    backend = inputs.read(summary_path, metrics_hashes[summary_path])
    protocol = inputs.read(EXP3 / "backend/protocol.json", backend["protocol_sha256"])
    _require(protocol["model_sha256"] == verified["smplx_sha256"] == model
             and protocol["corpus_sha256"] == inputs.hashes[EXP2 / "corpus.json"]
             and protocol["training"] == protocol["external_api_calls"] == 0, "EXP3 backend protocol")
    synthetic = inputs.read(EXP2 / "dataset/manifest.json", exp2_verified["inputs"]["dataset/manifest.json"])
    synthetic = {row["case_id"]: row for row in synthetic["rows"] if row["tier"] == 0}
    cases = {row["id"]: row for row in rows}
    history = dict(_historical_cases(inputs))
    cells = {(x["case_id"], x["tier"], x["fusion"]): x for x in backend["rows"] if x["group"] == "C_reference"}
    for cohort, directory, tier, case_ids, modes in (
            (TIER0, "fusion-synthetic-replay", 0, tuple(cases), ("equal",)),
            (HISTORICAL, "fusion-historical", "historical", HISTORY_IDS, ("equal", "anchored"))):
        base = EXP3 / directory
        path = base / "summary.json"
        fusion_hashes = {Path(p).resolve(): digest for p, digest in protocol["inputs"].items()}
        _require(metrics_hashes[path] == fusion_hashes[path], path)
        fusion = inputs.read(path, fusion_hashes[path])
        fit_protocol = inputs.read(base / "protocol.json", fusion["protocol_sha256"])
        _require(fit_protocol["smplx_sha256"] == model and fit_protocol["training"] == 0
                 and fit_protocol["external_api_calls"] == 0, base)
        group = []
        for case_id in case_ids:
            historical = cohort == HISTORICAL
            row = history[case_id] if historical else cases[case_id]
            source, = (x for x in fit_protocol["rows"] if (x["case_id"], x["tier"]) == (case_id, tier))
            cache = inputs.bind(source["cache"], source["cache_sha256"])
            manifest = row if historical else synthetic[case_id]
            images = row["images"] if historical else manifest["rgb_files"]
            _require(source["rgb_sha256"] == manifest["rgb_sha256"] and len(images) == 3, case_id)
            for image, digest in zip(images, source["rgb_sha256"], strict=True):
                inputs.bind(image, digest)
            for mode in modes:
                cell = cells[case_id, tier, mode]
                fit, = (x for x in fusion["rows"] if (x["case_id"], x["tier"], x["mode"]) == (case_id, tier, mode))
                _require(cell["available"] and fit["available"] and cell["coarse_sha256"] == fit["pose_sha256"],
                         f"{case_id} {tier} {mode} coarse receipt")
                pose = inputs.bind(fit["pose"], fit["pose_sha256"])
                q, t, betas = load_shape_pose(pose)
                target = np.asarray(source["target_betas"], dtype=np.float32)
                _require(np.array_equal(betas, target) and np.array_equal(target, np.asarray(row["betas"], dtype=np.float32)),
                         f"{case_id} target betas")
                exact_path = inputs.bind(cell["exact"])
                exact = inputs.read(exact_path)
                contacts = exact["source_edges"]
                if historical:
                    sketch = load_sketch(row["hh"])
                    hypothesis, = sketch["hypotheses"]
                    choices, errors = resolve_observation(hypothesis["contacts"], row["semantic_regions"],
                                                          set(row["regions"]), allow_thigh_touch=True)
                    _require(not errors and choices == [[(e["body_part"], e["surface"], e["role"]) for e in contacts]],
                             f"{case_id} archived HH contact binding")
                else:
                    _require(contacts == row["contacts"], f"{case_id} original synthetic contacts")
                baseline_raw = exact["raw_reference"]
                baseline_final = exact["final_reference"]
                _require(_compact(baseline_raw) == cell["raw"] and
                         _compact(baseline_final) == cell["independent_certificate"], exact_path)
                group.append(dict(**_case(inputs, row, contacts), id=f"{cohort}/{case_id}/{mode}", cohort=cohort,
                                  q=q, t=t, betas=betas, coarse_path=str(pose), coarse_file_sha256=inputs.hashes[pose],
                                  coarse_sha256=fit["pose_sha256"], coarse_arrays_sha256=_array_hashes(q, t),
                                  archived_exact=str(exact_path), archived_exact_sha256=inputs.hashes[exact_path],
                                  baseline_raw=baseline_raw, baselines={"exp3_original_c": baseline_final["status"]},
                                  reference_pose=row.get("reference_pose"), reference_sha256=row.get("reference_sha256"),
                                  fusion=mode, tier=tier, contact_source="archived_HH" if historical else "synthetic_C",
                                  hh_sketch=row.get("hh"), rgb_sha256=source["rgb_sha256"],
                                  cameras_sha256=_canonical_sha(source["cameras"]), observations_sha256=inputs.hashes[cache],
                                  archived_metrics={k: fit[k] for k in ("mpjpe_mm", "pa_mpjpe_mm", "limb_p50_deg",
                                                    "limb_p90_deg", "local_rms_deg", "root_rotation_deg") if k in fit}))
        _require(sum(x["baselines"]["exp3_original_c"] == "pass" for x in group) == int(cohort == TIER0),
                 f"{cohort} baseline")
        yield from group


def load_trials(model_path=None):
    """Return the frozen model, all 66 trials and their read-only file ledger."""
    from .body import load_shape_pose

    inputs = Inputs()
    verified = inputs.read(EXP2 / "verification.json")
    corpus = inputs.read(EXP2 / "corpus.json", verified["inputs"]["corpus.json"])
    rows = corpus["cases"]
    _require(len(rows) == len({r["id"] for r in rows}) == 12 and corpus["ground_z_m"] == 0, "EXP2 corpus")
    primary = inputs.read(EXP2 / "probe/verified-shard-0/lock.json")
    model_hash = corpus["model_sha256"]
    _require(primary["model_sha256"] == model_hash, "model identity")
    model = inputs.bind(model_path or os.environ.get("AZIMUTH_SMPLX_PATH") or primary["model"], model_hash)
    inputs.bind(Path(__file__).with_name("acceptance.py"),
                next(value for path, value in primary["sources"].items() if Path(path).name == "acceptance.py"))
    references = {}
    for row in rows:
        path = inputs.bind(row["reference_pose"], row["reference_sha256"])
        q, t, betas = load_shape_pose(path)
        _require(_array_hashes(q, t)["q"] == row["q_sha256"]
                 and np.array_equal(betas, np.asarray(row["betas"], dtype=np.float32)), path)
        references[row["id"]] = q, t, betas
    trials = list(_probe_trials(inputs, rows, references, verified, model_hash))
    trials.extend(_exp3_trials(inputs, rows, model_hash, verified))
    expected = dict.fromkeys((*PROBE_GROUPS, TIER0), 12) | {HISTORICAL: 6}
    _require(Counter(x["cohort"] for x in trials) == expected and len({x["id"] for x in trials}) == 66, "66 trials")
    return model, trials, inputs


def _compact(report):
    cad, body = report["cad"], report["self_intersection"]
    contacts = report["contacts"]
    return dict(status=report["status"], cad_status=cad["status"], cad_pairs=cad["surface_pair_count"],
                inside_body_vertices=cad["inside_body_vertices"], inside_cad_vertices=cad["inside_cad_vertices"],
                blocking_self_pairs=body["new_pair_count"], self_status=body["status"],
                ground_min_mm=report["ground_min_mm"], support=report["support"]["status"],
                contacts=report["checks"]["contacts"], naturalness_rule=report["checks"]["naturalness"],
                intent_rows=len(contacts), fulfilled_intent_rows=sum(edge["status"] == "pass" for edge in contacts))


def _certificate_matches(current, expected, context):
    _require({k:v for k,v in current.items() if k!="timing_s"} ==
             {k:v for k,v in expected.items() if k!="timing_s"},context)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {key: _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(val) for val in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _init_worker():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _runtime(model, trial):
    from .acceptance import StaticVerifier
    from .body import ShapeBodyModel
    from .geometry import OriginalMesh
    from .node_b import read_triangular_obj
    from .solver_core import sample_atlas

    body_key = (model, tuple(trial["betas"]))
    verifier_key = (body_key, tuple(trial["verifier_options"][name] for name in OPTIONS))
    cad_key = (trial["cad_sha256"], trial["regions_sha256"])
    bodies = _WORKER_CACHE.setdefault("bodies", {})
    verifiers = _WORKER_CACHE.setdefault("verifiers", {})
    cads = _WORKER_CACHE.setdefault("cads", {})
    if body_key not in bodies:
        body = ShapeBodyModel(model, trial["betas"])
        bodies[body_key] = body, sample_atlas(body)
    body, atlas = bodies[body_key]
    if verifier_key not in verifiers:
        verifiers[verifier_key] = StaticVerifier(body, **trial["verifier_options"])
    if cad_key not in cads:
        mesh = OriginalMesh(*read_triangular_obj(Path(trial["cad_obj"])), trial["regions"])
        _require(mesh.sha256 == trial["cad_array_sha256"], f"{trial['id']} worker CAD")
        cads[cad_key] = mesh
    if trial.get("contact_source") == "archived_HH":
        _require(all(e["samples"] == atlas[e["body_part"]].tolist() for e in trial["contacts"]),
                 f"{trial['id']} original historical sample atlas")
    return body, verifiers[verifier_key], cads[cad_key]


def _trial_record(trial):
    return {key: value for key, value in trial.items() if key not in {"q", "t", "baseline_raw"}}


def _run_trial(model, trial, destination, check_raw):
    from .body import save_shape_pose
    from scipy.spatial.transform import Rotation

    start = perf_counter()
    body, verifier, cad = _runtime(model, trial)
    q, t, contacts = trial["q"], trial["t"], trial["contacts"]
    raw = verifier.evaluate(q, t, cad, contacts)
    _certificate_matches(raw, trial["baseline_raw"], f"{trial['id']} archived raw certificate")
    row = dict(**_trial_record(trial), raw=raw, rescue_eligible=raw["status"] == "fail")
    if check_raw:
        return dict(**row, wall_s=perf_counter() - start)

    from .robust_refiner import refine

    wall, cpu = perf_counter(), process_time()
    result = refine(body, verifier, cad, q.copy(), t.copy(), deepcopy(contacts))
    solver_wall_s, solver_cpu_s = perf_counter() - wall, process_time() - cpu
    nq, nt = _arrays(result["q"], result["t"])
    final = verifier.evaluate(nq, nt, cad, contacts)
    _certificate_matches(final, result["report"], f"{trial['id']} solver final certificate")
    accepted = final["status"] == "pass"
    angles = np.rad2deg((Rotation.from_rotvec(q).inv()*Rotation.from_rotvec(nq)).magnitude())
    maximum = float(angles[1:].max())
    base = result["foundation"]
    route = base["route"] if base else "unchanged_coarse" if raw["status"]=="pass" else None
    upper_init = result["upper_init"]
    fallback = route=="contact_seeded_fallback" or upper_init=="analytic_fallback"
    if not accepted:
        fidelity = "rejected"
    elif fallback:
        fidelity = "high_drift_fallback" if maximum>25. else "bounded_fallback"
    else:
        fidelity = "high_drift_direct" if maximum>25. else "shape_preserving_direct"
    path = destination / "poses" / (trial["id"].replace("/", "__") + ".npz")
    # Preserve the normal pose archive contract and include the exact coarse arrays for review.
    with BytesIO() as stream:
        save_shape_pose(stream, nq, nt, trial["betas"])
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            foundation = {} if base is None else dict(foundation_q=base["q"],foundation_t=base["t"])
            np.savez(path, **dict(archive), coarse_q=q, coarse_t=t, **foundation)
    return dict(**row, status=result["status"], trace=result["trace"], solver_report=result["report"], final=final,
                accepted=accepted, rescued=row["rescue_eligible"] and accepted,
                upper_init=upper_init,foundation_route=route,stage_a_passed=result["stage_a_passed"],
                fidelity=fidelity,local_max_deg=maximum,root_deg=float(angles[0]),
                root_shift_mm=float(1000*np.linalg.norm(nt-t)),
                coarse_pass_kept=raw["status"] == final["status"] == "pass",
                pose=str(path.relative_to(destination)), pose_sha256=_file_sha(path),
                final_arrays_sha256=_array_hashes(nq, nt), solver_cpu_s=solver_cpu_s,
                solver_wall_s=solver_wall_s, wall_s=perf_counter() - start)


def _denominators(trials, results):
    cohorts = {}
    for cohort in dict.fromkeys([x["cohort"] for x in trials] + ["all"]):
        group = [x for x in trials if cohort in (x["cohort"], "all")]
        completed = [results[x["id"]] for x in group if x["id"] in results]
        eligible = sum(x["baseline_raw"]["status"] == "fail" for x in group)
        modes = sorted({mode for x in group for mode in x["baselines"]})
        baseline = {}
        for mode in modes:
            subset = [x for x in group if mode in x["baselines"]]
            baseline[mode] = dict(total=len(subset), accepted=sum(x["baselines"][mode] == "pass" for x in subset),
                                  rescue_eligible=sum(x["baseline_raw"]["status"] == "fail" for x in subset),
                                  rescued=sum(x["baseline_raw"]["status"] == "fail" and x["baselines"][mode] == "pass"
                                              for x in subset))
        stats = dict(total=len(group), raw_pass=sum(x["baseline_raw"]["status"] == "pass" for x in group),
                     rescue_eligible=eligible, baseline=baseline)
        if completed:
            stats.update(completed=sum("raw" in x for x in completed), errors=sum("error" in x for x in completed))
        if any("accepted" in x or "error" in x for x in completed):
            stats.update(accepted=sum(x.get("accepted", False) for x in completed),
                         rescued=sum(x.get("rescued", False) for x in completed),
                         coarse_pass_kept=sum(x.get("coarse_pass_kept", False) for x in completed),
                         fidelity=dict(Counter(x["fidelity"] for x in completed if "fidelity" in x)))
        cohorts[cohort] = stats
    return cohorts


def _write_json(path, value):
    path.write_text(json.dumps(_jsonable(value), allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="list the frozen trial IDs")
    action.add_argument("--loader-only", action="store_true", help="verify and record inputs without the solver")
    action.add_argument("--check-raw", action="store_true", help="also replay raw verifier reports without the solver")
    parser.add_argument("--trial", action="append", default=[], metavar="ID", help="run only this trial (repeatable)")
    parser.add_argument("--workers", type=int, default=4, help="parallel CPU worker processes (default: 4)")
    parser.add_argument("--smplx", type=Path, help="optional alternate path to the identical archived model")
    parser.add_argument("--output", type=Path, help="fresh directory inside a P0.5 audit")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    for name in THREAD_ENV:
        os.environ[name] = "1"
    started = datetime.now(timezone.utc)
    wall = perf_counter()
    model, trials, inputs = load_trials(args.smplx)
    known = {x["id"] for x in trials}
    if set(args.trial) - known:
        parser.error(f"unknown trial IDs: {sorted(set(args.trial) - known)}")
    selected = [x for x in trials if not args.trial or x["id"] in args.trial]
    if args.list:
        print("\n".join(x["id"] for x in selected))
        return 0

    solver_path = Path(__file__).with_name("robust_refiner.py")
    if not args.loader_only and not args.check_raw:
        if not solver_path.is_file():
            parser.error("robust_refiner.py is missing; use --loader-only or --check-raw for preflight")
        from .robust_refiner import refine
        if not callable(refine):
            parser.error("robust_refiner.refine must be callable")
        inputs.bind(solver_path)
    mode = "loader" if args.loader_only else "raw-smoke" if args.check_raw else "smoke" if args.trial else "benchmark"
    default = AUDIT / (P05_PREFIX+started.strftime("%Y%m%dT%H%M%SZ")) / mode
    output = (args.output or default).resolve()
    if not output.is_relative_to(AUDIT.resolve()):
        parser.error("--output must be a fresh directory inside the P0.5 audit")
    parts = output.relative_to(AUDIT.resolve()).parts
    if len(parts)<2 or not parts[0].startswith(P05_PREFIX):
        parser.error("--output must be a fresh directory inside the P0.5 audit")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("p0_benchmark", "acceptance", "body", "geometry", "solver", "solver_core",
                 "thigh_contact", "toe_intrinsic", "fold_diagnostics", "coarse_foundation_retry",
                 "hand_seed", "pose_priors", "seated_foundation"):
        inputs.bind(Path(__file__).with_name(f"{name}.py"))
    protocol = dict(started_utc=started.isoformat(), mode=mode, cwd=str(Path.cwd()), command=[
        sys.executable, "-B", "-m", __package__ + ".p0_benchmark", *(sys.argv[1:] if argv is None else argv)],
        workers=min(args.workers, len(selected)), threads_per_worker=1, thread_env=dict.fromkeys(THREAD_ENV, "1"),
        training_runs=0, external_api_calls=0, model=str(model), model_sha256=inputs.hashes[model],
        units=dict(q="native axis-angle radians", t="native metres", cad="furniture metres",
                   distances="millimetres", perturbation_angles="degrees", timing="seconds"),
        scope="fixed coarse poses and supplied contacts, conditional original-verifier benchmark",
        fixed_baselines="archived EXP2 stock/flexible and EXP3 C original-backend certificates",
        inputs={str(path): digest for path, digest in inputs.hashes.items()},
        expected_full_matrix=_denominators(trials, {}), selected_denominators=_denominators(selected, {}),
        trials=[dict(**_trial_record(x), raw_status=x["baseline_raw"]["status"]) for x in selected])
    _write_json(output / "protocol.json", protocol)
    results = {}
    if not args.loader_only:
        (output / "poses").mkdir()
        with (output / "reports.jsonl").open("x", encoding="utf-8") as stream, ProcessPoolExecutor(
                max_workers=protocol["workers"], initializer=_init_worker) as workers:
            pending = {workers.submit(_run_trial, model, trial, output, args.check_raw): trial for trial in selected}
            for future in as_completed(pending):
                trial = pending[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = dict(**_trial_record(trial), error=f"{type(exc).__name__}: {exc}",
                               traceback="".join(traceback.format_exception(exc)))
                results[trial["id"]] = row
                stream.write(json.dumps(_jsonable(row), allow_nan=False) + "\n")
                stream.flush()
                print(trial["id"], row.get("error") or row.get("final", row.get("raw"))["status"], flush=True)
    inputs.verify_unchanged()
    report = dict(mode=mode, total_matrix_trials=len(trials), selected=len(selected), inputs_unchanged=True,
                  elapsed_s=perf_counter() - wall, protocol_sha256=_file_sha(output / "protocol.json"),
                  cohorts=_denominators(selected, results))
    _write_json(output / "summary.json", report)
    print(json.dumps(report), flush=True)
    return int(any("error" in row for row in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
