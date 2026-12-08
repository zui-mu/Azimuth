"""Lock the L5 comparison and evaluate the independent cohort once.

The training CLI registers add_score_parser(subparsers) and dispatches
score_l5(args). The independent custodian supplies a hashed JSON manifest:
{"schema": "azimuth-l5-independent-manifest/1", "cases": [
    {"pose_id": "...", "case_dir": "path relative to the manifest"}]}.
Each folder is a normal compile-l5 independent case. The lock-only path takes
the expected digest from the custodian and never opens that manifest.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, time

import cv2
import numpy as np
import torch

import azimuth.body
from azimuth.body import BodyModel, load_pose, save_pose
from ..asset_contract import sha256, validate_manifest
from ..assets.posed import export_bound_pose
from ..assets.roundtrip import forward, position_error, read_json, write_json
from ..dataset.contracts import check_hash, load_supervision
from ..dataset.l5 import copy_binding, get_catalogue, resolve, verify_ready_case
from ..dataset.l5_contract import check_partition, digest, hex_sha, load_runtime
from ..geometry.coarse import fit_arm
from ..model.l5 import load_checkpoint, run as predict
from ..observations.keypoints import INDICES, save_observations
from .evaluate import measurements
from .l5 import validate_protocol, verify_protocol
from .l5_physics import evaluate_pose, frozen_scene, refine_pose, shared_contacts


ARMS = ("G1", "N1", "N2")
PHASES = ("first", "aftercare")
LEDGER = Path(__file__).resolve().parents[3] / "outputs/local_audit/l5-independent-reveals"
LOCK_SCHEMA = "azimuth-l5-score-lock/1"


def add_score_parser(subparsers):
    parser = subparsers.add_parser("score-l5", help="lock or reveal the independent L5 comparison")
    for name in ("protocol", "dataset", "selection", "independent-manifest", "lock", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(),
                            required=name != "output")
    parser.add_argument("--independent-manifest-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock-only", action="store_true")
    mode.add_argument("--reveal", action="store_true")
    return parser


def _write_once(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def claim_reveal(ledger, seals, lock_sha):
    """Claim by cohort, independent of the order, selection or output path."""
    cohort = digest(sorted(row["pose_fingerprint"] for row in seals))
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / f"{cohort}.json"
    try:
        _write_once(path, dict(schema="azimuth-l5-reveal/1", status="claimed",
                               cohort_sha256=cohort, score_lock_sha256=lock_sha,
                               registered=len(seals), unix_seconds=time()))
    except FileExistsError as error:
        raise ValueError(f"L5 independent cohort already claimed: {path}") from error
    return path


def match_sealed_case(seal, case):
    """An opened case must project exactly to the public compiler receipt."""
    public = {key: value for key, value in case.items() if key != "source_certificate"}
    if (case.get("fit_status") != "fit" or case.get("source_certificate_status") != "pass"
            or case.get("split") != "independent" or not case.get("source_certificate")
            or dict(public, fit_status="sealed_fit", source_certificate_status="sealed_pass") != seal):
        raise ValueError("Independent case does not match its exact public seal")


def promotion(rows, pose_ids, rules):
    by_key = {(r["pose_id"], r["arm"], r["phase"]): r for r in rows}
    result = {}
    for arm in ARMS[1:]:
        pairs, regressions, missing = [], [], []
        for ident in pose_ids:
            first = [by_key.get((ident, a, "first"), {}) for a in ("G1", arm)]
            if all(r.get("status") == "scored" for r in first):
                pairs.append(first)
            for phase in PHASES:
                baseline = by_key.get((ident, "G1", phase), {})
                learned = by_key.get((ident, arm, phase), {})
                certified = baseline.get("physical_status") == "pass"
                lost_geometry = learned.get("physical_status") != "pass"
                lost_editable = (baseline.get("readback_status") == "pass"
                                 and learned.get("readback_status") != "pass")
                if certified and (lost_geometry or lost_editable):
                    regressions.append(dict(pose_id=ident, phase=phase))
                if any(r.get("status") != "scored" or r.get("readback_status") != "pass"
                       for r in (baseline, learned)):
                    missing.append(dict(pose_id=ident, phase=phase))
        medians = {}
        for key, pct in (("pelvis_mm", rules["root_relative_percent"]),
                         ("mpjpe55_mm", rules["mpjpe55_relative_percent"])):
            if pairs:
                base = float(np.median([a[key] for a, _ in pairs]))
                learned = float(np.median([b[key] for _, b in pairs]))
                floor = rules["tiny_baseline_mm"]
                limit = floor if base <= floor else base * (1. - pct / 100)
                medians[key] = dict(g1=base, learned=learned, maximum=limit, pass_gate=learned <= limit)
        improved = sum(b["mpjpe55_mm"] < a["mpjpe55_mm"] for a, b in pairs)
        regressions_by_pose = len({row["pose_id"] for row in regressions})
        result[arm] = dict(
            registered_count=len(pose_ids), paired_count=len(pairs), median_metrics=medians,
            improved_mpjpe55_count=improved, certified_g1_regressions=regressions,
            incomplete=missing,
            pass_gate=(len(pairs) == len(pose_ids) == 6 and not missing
                       and improved >= rules["improves_at_least_of_six"]
                       and regressions_by_pose <= rules["certified_g1_regressions"]
                       and all(row["pass_gate"] for row in medians.values())),
        )
    return result


def score_summary(rows, registered):
    summary = {}
    for arm in ARMS:
        for phase in (*PHASES, "crop_first"):
            group = [r for r in rows if r["arm"] == arm and r["phase"] == phase]
            measured = [r for r in group if r["status"] == "scored"]
            certified = [r for r in measured if r.get("physical_status") == "pass"]
            metrics = {}
            for key in ("pelvis_mm", "mpjpe55_mm", "pve_mm"):
                values = [row[key] for row in measured if key in row]
                metrics[key] = dict(
                    median=float(np.median(values)) if values else None,
                    p90=float(np.percentile(values, 90)) if values else None,
                )
            summary[f"{arm}/{phase}"] = dict(
                registered=registered, measured=len(measured), missing=registered - len(measured),
                certified=len(certified) if phase in PHASES else None,
                editable=sum(r.get("readback_status") == "pass" for r in measured) if phase in PHASES else None,
                certified_and_editable=sum(r.get("readback_status") == "pass" for r in certified)
                if phase in PHASES else None, metrics=metrics,
            )
    return summary


def _public_inputs(args):
    protocol = read_json(args.protocol)
    validate_protocol(protocol)
    manifest_path = args.dataset / "dataset.json"
    manifest = read_json(manifest_path)
    if manifest["schema"] != "azimuth-l5-dataset/1":
        raise ValueError("Expected a registered L5 dataset")
    catalogue = resolve(args.dataset, manifest["catalogue"])
    check_hash(catalogue, manifest["catalogue_sha256"])
    seal_link = manifest["independent_seal"]
    seal_path = resolve(args.dataset, seal_link["path"])
    check_hash(seal_path, seal_link["sha256"])
    seal = read_json(seal_path)
    if seal["schema"] != "azimuth-l5-blind-receipt/1":
        raise ValueError("Expected the public L5 independent seal")
    public = manifest["public_cases"]
    seals = seal["cases"]
    if (any(row["split"] not in ("train", "validation") for row in public)
            or any(row["split"] != "independent" or row["fit_status"] != "sealed_fit"
                   or row["source_certificate_status"] != "sealed_pass"
                   or not all(hex_sha(row.get(key)) for key in ("runtime_sha256", "scoring_sha256",
                                                                "source_certificate_sha256"))
                   for row in seals)
            or not check_partition(public + seals)["pass_gate"]):
        raise ValueError("The exact 20/6/6 L5 split and independent seals are required")
    assets, shared = get_catalogue(catalogue, scope="development")
    template_sha = sha256(shared["template"])
    for row in seals:
        if row["template_sha256"] != template_sha or any(
                row[key] != assets["l5_sofa_holdout"][key] for key in ("cad_sha256", "surface_sha256")):
            raise ValueError("The public independent seal uses a different template or CAD")
    return protocol, manifest_path, catalogue, seal_path, seals, public, shared


def _source_lock(protocol):
    from interaction_generation import acceptance, p4_joint_search

    for module, field in ((acceptance, "frozen_verifier_sha256"),
                          (p4_joint_search, "frozen_solver_sha256")):
        check_hash(Path(module.__file__), protocol[field])
    roots = (Path(__file__).resolve().parents[1], Path(azimuth.body.__file__).resolve().parent,
             Path(acceptance.__file__).resolve().parent)
    return {str(path): sha256(path) for root in roots for path in sorted(root.rglob("*.py"))
            if "tests" not in path.parts and not path.name.startswith("test_")}


def _binding_hashes(shared):
    binding = validate_manifest(read_json(shared["binding"]))
    rig = shared["binding"].parent / binding["assets"]["body"]["filename"]
    check_hash(rig, binding["assets"]["body"]["sha256"])
    template_sha = sha256(shared["template"])
    if binding["assets"]["template"]["sha256"] != template_sha:
        raise ValueError("Blender binding uses a different neutral template")
    return {key: sha256(path) for key, path in
            (("binding", shared["binding"]), ("body", rig), ("template", shared["template"]),
             ("blender", shared["blender"]))}


def _selected(args, public, shared):
    from . import l5_run

    protocol = read_json(args.protocol)
    manifest = args.dataset / "dataset.json"
    selection = read_json(args.selection)
    binding = dict(protocol_sha256=sha256(args.protocol), dataset_sha256=sha256(manifest),
                   catalogue_sha256=read_json(manifest)["catalogue_sha256"],
                   template_sha256=sha256(shared["template"]),
                   backend=protocol["backend"], promotion=protocol["promotion"], selection=protocol["selection"],
                   frozen_verifier_sha256=protocol["frozen_verifier_sha256"],
                   frozen_solver_sha256=protocol["frozen_solver_sha256"],
                   engine_sha256=sha256(Path(l5_run.__file__)),
                   score_engine_sha256=sha256(Path(__file__)))
    if (selection["schema"] != l5_run.SELECTION_LOCK
            or any(selection.get(key) != value for key, value in binding.items())
            or set(selection["selected"]) != set(ARMS[1:])):
        raise ValueError("L5 selection does not match the locked protocol, roster and arms")
    validation_path = args.selection.parent / "validation.json"
    training_path = args.selection.parent / "training.json"
    check_hash(validation_path, selection["validation_sha256"])
    check_hash(training_path, selection["training_sha256"])
    validation, training = read_json(validation_path), read_json(training_path)
    updates = selection["common_effective_updates"]
    schedule = protocol["training"]
    deadline = selection["scoring_deadline_unix"]
    if (type(updates) is not int or not 0 < updates <= schedule["maximum_updates"]
            or training["status"] != "selection_locked" or training["blind_supervision_opened"] is not False
            or training["effective_updates"] != dict.fromkeys(ARMS[1:], updates)
            or not np.isfinite(deadline) or training["scoring_deadline_unix"] != deadline
            or training["started_unix"] + schedule["total_seconds"] != deadline
            or set(validation) != set(ARMS[1:])):
        raise ValueError("L5 selection is missing the matched training budget and blind receipt")
    steps_by_arm = [{row["step"] for row in validation[arm]} for arm in ARMS[1:]]
    common = set.intersection(*steps_by_arm)
    if sorted(common) != training["common_validation_steps"] or not common or max(common) > updates:
        raise ValueError("L5 selected checkpoints did not share the locked validation schedule")
    validation_ids = {row["pose_id"] for row in public if row["split"] == "validation"}
    selected = {}
    body = BodyModel(shared["template"])
    train_cads = sorted({row["cad_sha256"] for row in public if row["split"] == "train"})
    for arm, record in selection["selected"].items():
        candidates = [row for row in validation[arm] if row["step"] in common]
        for row in candidates:
            scores = row["scores"]
            if (set(scores["baseline"]) != validation_ids or not scores["predicted"].keys() <= validation_ids
                    or l5_run.selection_score(scores["baseline"], scores["predicted"]) != row["score"]):
                raise ValueError("L5 checkpoint selection used mismatched validation identities or scores")
        best = l5_run.select_checkpoint(candidates)
        if best is None or any(best[key] != record[key] for key in ("path", "sha256", "step", "score")):
            raise ValueError(f"Selected {arm} checkpoint does not reproduce the validation ranking")
        path = resolve(args.selection.parent, record["path"])
        check_hash(path, record["sha256"])
        _, state = load_checkpoint(path, body, shared["template"])
        if (state.get("arm") != arm or state["seed"] != 1701 or state["step"] != record["step"]
                or not 0 < state["step"] <= updates or state["training_cad_sha256"] != train_cads
                or state.get("binding_sha256") != digest(binding)
                or any(not torch.isfinite(tensor).all() for tensor in state["state"].values())):
            raise ValueError(f"Selected checkpoint does not match L5 {arm} training provenance")
        selected[arm] = dict(path=str(path), sha256=record["sha256"], step=state["step"])
    return selected, deadline


def _lock_document(args, inputs):
    protocol, manifest, catalogue, seal, seals, public, shared = inputs
    if not hex_sha(args.independent_manifest_sha256):
        raise ValueError("Expected a custodian-supplied SHA-256 for the private manifest")
    selected, deadline = _selected(args, public, shared)
    return dict(
        schema=LOCK_SCHEMA, protocol_sha256=sha256(args.protocol),
        dataset_sha256=sha256(manifest), catalogue_sha256=sha256(catalogue),
        selection_sha256=sha256(args.selection), public_seal_sha256=sha256(seal),
        independent_manifest=dict(path=str(args.independent_manifest),
                                  sha256=args.independent_manifest_sha256),
        seals=seals, selected=selected, deadline_unix=deadline, backend=protocol["backend"],
        promotion=protocol["promotion"], augmentation=protocol["augmentation"],
        source_sha256=_source_lock(protocol), blender=_binding_hashes(shared),
    )


def _opened_cases(path, expected_sha, seals):
    check_hash(path, expected_sha)
    doc = read_json(path)
    by_id = {row["pose_id"]: row for row in doc["cases"]}
    if (doc["schema"] != "azimuth-l5-independent-manifest/1"
            or len(by_id) != len(doc["cases"]) or set(by_id) != {row["pose_id"] for row in seals}):
        raise ValueError("Private manifest must contain exactly the six sealed L5 case identities")
    result = []
    for seal in seals:
        entry = by_id[seal["pose_id"]]
        if set(entry) != {"pose_id", "case_dir"} or not isinstance(entry["case_dir"], str):
            raise ValueError("Unexpected private case manifest fields")
        folder = resolve(path.parent, entry["case_dir"])
        case = read_json(folder / "case.json")
        match_sealed_case(seal, case)
        result.append((case, folder))
    return result


def _budget(deadline):
    if perf_counter() >= deadline:
        raise TimeoutError("L5 scoring allowance exhausted")


def _geometry(path, pose, body):
    """Validate immutable geometry against the pose and frozen neutral model."""
    q, t = load_pose(pose)
    expected = forward(body, q, t, np.eye(4))
    with np.load(path, allow_pickle=False) as packet:
        if (not np.array_equal(packet["q_native"], q) or not np.array_equal(packet["t_native_m"], t)
                or not np.array_equal(packet["faces"], body.faces)
                or any(packet[key].shape != expected[key].shape or not np.isfinite(packet[key]).all()
                       or position_error(packet[key], expected[key])["max_mm"] > .001 for key in expected)):
            raise ValueError(f"Sealed geometry does not reproduce its native L5 pose: {path}")
    return q, t


def _predict_arm(arm, observations, initial, assets, checkpoints, output):
    if arm == "G1":
        return initial, initial.with_name("coarse_geometry.npz")
    weights = checkpoints[arm]
    path = Path(weights["path"])
    check_hash(path, weights["sha256"])
    prediction = predict(observations, initial, assets, path, output)
    pose, mesh = output / "pose.npz", output / "geometry.npz"
    check_hash(pose, prediction["pose_sha256"])
    check_hash(mesh, prediction["geometry_sha256"])
    if (prediction["checkpoint_sha256"] != weights["sha256"] or prediction["training_cad_seen"]
            or prediction["observations_sha256"] != sha256(observations)
            or prediction["initial_sha256"] != sha256(initial)):
        raise ValueError("Independent prediction failed runtime/checkpoint binding")
    return pose, mesh


def _crop_runtime(folder, doc, packet, template, settings, output):
    """Apply the crop, then express surviving rays in the frozen fit coordinates."""
    scale = settings["scale"]
    tx, ty = settings["shift_px"]
    matrix = np.array([[scale, 0., tx], [0., scale, ty], [0., 0., 1.]])
    cameras, image_hashes = [], []
    output.mkdir()
    rgb = output / "rgb"
    rgb.mkdir()
    for i, row in enumerate(doc["cameras"]):
        name = row["id"] + ".png"
        source = folder / "rgb" / name
        check_hash(source, doc["rgb_sha256"][i])
        width, height = row["width"], row["height"]
        image = cv2.imread(str(source))
        if image is None or image.shape[:2] != (height, width):
            raise ValueError("Crop fixture RGB disagrees with the registered frame size")
        cropped = cv2.warpAffine(image, matrix[:2], (width, height))
        if not cv2.imwrite(str(rgb / name), cropped):
            raise OSError(f"Cannot record transformed frame {name}")
        image_hashes.append(sha256(rgb / name))
        cameras.append(dict(row, K=(matrix @ row["K"]).tolist(),
                            pixel_from_source=(matrix @ row["pixel_from_source"]).tolist()))
    uv = packet["uv_px"] * scale + [tx, ty]
    limits = np.array([[row["width"], row["height"]] for row in cameras])[:, None, :]
    valid = packet["valid"] & (uv >= 0).all(axis=-1) & (uv < limits).all(axis=-1)
    # The public loaders require E2's fixed K. Applying H to both pixels
    # and K preserves rays. Apply H^-1 before using the locked interface.
    write_json(output / "crop.json", dict(
        cameras=cameras, rgb_sha256=image_hashes, pixel_transform=matrix.tolist(),
        mapped_to_fixed_optics=True, observation_source="warped_cached_detections",
        dropped_by_crop=int(np.count_nonzero(packet["valid"] & ~valid))))
    packet = dict(packet, uv_px=(uv - [tx, ty]) / scale, valid=valid)
    data = tuple(packet[key][:, INDICES] for key in ("uv_px", "confidence", "valid"))
    observed = save_observations(output / "g1-input", doc["cameras"], data, "L5 score-only calibrated crop")
    g1 = output / "g1"
    g1.mkdir()
    fit = fit_arm(observed, template, g1)
    if fit["status"] != "fit":
        raise ValueError(f"Crop G1 did not fit: {fit['status']}")
    np.savez_compressed(output / "observations.npz", **packet)
    triangulation = read_json(g1 / "triangulation.json")
    write_json(output / "triangulation.json", triangulation)
    initial = g1 / "coarse_pose.npz"
    observations = output / "observations.json"
    write_json(observations, dict(doc, initial_sha256=sha256(initial),
                                 arrays_sha256=sha256(output / "observations.npz"),
                                 triangulation_sha256=sha256(output / "triangulation.json")))
    return observations, initial


def _runtime_case(case, folder, asset, shared, checkpoints, output, deadline, scene, body,
                  crop_settings=None):
    """Produce all arm poses without touching the score cameras or supervision."""
    output.mkdir()
    rt = folder / "runtime"
    initial = rt / "g1/coarse_pose.npz"
    observations = rt / "observations.json"
    check_hash(observations, case["runtime_sha256"])
    doc, packet, _ = load_runtime(observations, initial, asset["cad"], asset["surfaces"], shared["template"])
    if doc["pose_id"] != case["pose_id"] or doc["furniture_id"] != case["furniture_id"]:
        raise ValueError("Runtime case differs from the independent seal")
    for ident, digest_hex in zip(doc["fit_ids"], doc["rgb_sha256"], strict=True):
        check_hash(folder / "rgb" / f"{ident}.png", digest_hex)
    torch.set_num_threads(1)
    contacts = shared_contacts(*scene[:3], *load_pose(initial))
    axes = np.asarray(doc["cameras"][0]["R"])[:2]
    write_json(output / "shared-contacts.json", dict(contacts=contacts, source="G1_and_original_CAD",
                                                     g1_sha256=sha256(initial), axes=axes.tolist()))
    results = {}
    runtime_assets = dict(asset, template=shared["template"])
    for arm in ARMS:
        arm_out = output / arm
        arm_out.mkdir()
        started = perf_counter()
        try:
            _budget(deadline)
            pose, mesh = _predict_arm(arm, observations, initial, runtime_assets,
                                      checkpoints, arm_out / "prediction")
            q, t = _geometry(mesh, pose, body)
            results[arm, "first"] = dict(pose=str(pose), geometry=str(mesh), pose_sha256=sha256(pose),
                                         geometry_sha256=sha256(mesh), seconds=perf_counter() - started)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            results[arm, "first"] = dict(failure=type(error).__name__, reason=str(error))
            results[arm, "aftercare"] = dict(failure="no_first_pose")
            continue
        started = perf_counter()
        try:
            _budget(deadline)
            torch.set_num_threads(1)
            receipt, (after_q, after_t) = refine_pose(scene, (q, t), contacts, axes)
            pose, mesh = arm_out / "aftercare-pose.npz", arm_out / "aftercare-geometry.npz"
            save_pose(pose, after_q, after_t)
            after_q, after_t = load_pose(pose)
            np.savez_compressed(mesh, **forward(body, after_q, after_t, np.eye(4)), faces=body.faces,
                                q_native=after_q, t_native_m=after_t)
            write_json(arm_out / "aftercare.json", receipt)
            results[arm, "aftercare"] = dict(pose=str(pose), geometry=str(mesh), pose_sha256=sha256(pose),
                                             geometry_sha256=sha256(mesh), seconds=perf_counter() - started,
                                             solver_status=receipt["status"])
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            results[arm, "aftercare"] = dict(failure=type(error).__name__, reason=str(error))
    if crop_settings is not None:
        try:
            _budget(deadline)
            torch.set_num_threads(2)
            obs, init = _crop_runtime(folder, doc, packet, shared["template"], crop_settings,
                                      output / "score-only-crop")
            for arm in ARMS:
                start = perf_counter()
                try:
                    _budget(deadline)
                    pose, mesh = _predict_arm(arm, obs, init, runtime_assets, checkpoints,
                                              output / "score-only-crop" / arm)
                    _geometry(mesh, pose, body)
                    results[arm, "crop_first"] = dict(pose=str(pose), geometry=str(mesh),
                        pose_sha256=sha256(pose), geometry_sha256=sha256(mesh), seconds=perf_counter() - start)
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    results[arm, "crop_first"] = dict(failure=type(error).__name__, reason=str(error))
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            results.update({(arm, "crop_first"): dict(failure=type(error).__name__, reason=str(error))
                            for arm in ARMS})
    write_json(output / "runtime-pose-seal.json", {f"{a}/{p}": r for (a, p), r in results.items()})
    return results


def _score_surface(case, asset, registered_cad, declared_graph):
    """Resolve certificate-bound aliases only in the independent score pass."""
    source = Path(case["source_certificate"])
    check_hash(source, case["source_certificate_sha256"])
    proof = read_json(source)
    aliases = proof.get("original_regions", {})
    if not aliases:
        return registered_cad
    if (proof["pose_sha256"] != case["pose_fingerprint"]
            or proof["cad_sha256"] != asset["cad_sha256"]
            or proof.get("surfaces_sha256") != asset["surface_sha256"]
            or proof["template_sha256"] != case["template_sha256"]
            or proof["declared_graph"] != declared_graph):
        raise ValueError("Independent contact aliases do not match the sealed source")
    regions = registered_cad.regions
    named = {entry["surface"] for entry in declared_graph}
    if not isinstance(aliases, dict):
        raise ValueError("Independent contact aliases must map names to original face indices")
    for name, faces in aliases.items():
        if (not isinstance(name, str) or name not in named or name == "ground" or name in regions
                or not isinstance(faces, list) or not faces
                or any(type(face) is not int or not 0 <= face < len(registered_cad.faces) for face in faces)
                or len(faces) != len(set(faces))):
            raise ValueError("Independent contact alias must name a declared finite patch of original CAD")
    surface = type(registered_cad)(registered_cad.vertices, registered_cad.faces, {**regions, **aliases})
    if surface.sha256 != registered_cad.sha256:
        raise ValueError("Independent contact aliases changed registered mesh topology")
    return surface


def _score_case(case, folder, asset, catalogue, shared, output, candidates, deadline, scene):
    """Open the score side after all comparison poses have been written."""
    rows = []
    ident = case["pose_id"]
    try:
        _budget(deadline)
        verify_ready_case(case, folder, catalogue, shared)
        meta, label = load_supervision(folder / "scoring/supervision.json", ident, "independent")
        cameras = read_json(folder / "camera_lock.json")
        if (meta["frames"] != cameras["cameras"] or meta["image_sha256"] != cameras["rgb_sha256"]
                or meta["cad_sha256"] != case["cad_sha256"] or meta["template_sha256"] != case["template_sha256"]):
            raise ValueError("Score cameras, RGB or model identity differ from the case lock")
        score_surface = _score_surface(case, asset, scene[-2], meta["declared_graph"])
        binding = copy_binding(shared["binding"], asset["cad"], output / "binding")
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        return [dict(pose_id=ident, arm=arm, phase=phase, status="score_inputs_failed", reason=str(error))
                for arm in ARMS for phase in (*PHASES, "crop_first")]
    for arm in ARMS:
        for phase in PHASES:
            record = candidates[arm, phase]
            row = dict(pose_id=ident, arm=arm, phase=phase, **record)
            rows.append(row)
            if "failure" in record:
                row["status"] = "runtime_failed"
                continue
            pose, mesh = Path(record["pose"]), Path(record["geometry"])
            destination = output / arm / f"score-{phase}"
            destination.mkdir()
            try:
                _budget(deadline)
                check_hash(pose, record["pose_sha256"])
                check_hash(mesh, record["geometry_sha256"])
                with np.load(mesh, allow_pickle=False) as geometry:
                    row.update(measurements(geometry["joints"], geometry["vertices"], label, meta["frames"][4:]))
                torch.set_num_threads(1)
                certificate = evaluate_pose(scene[-1], score_surface, pose, meta["declared_graph"])
                write_json(destination / "physical.json", certificate)
                row.update(status="scored", physical_status=certificate["status"],
                           physical_checks=certificate["checks"], ground_min_mm=certificate["ground_min_mm"],
                           physical_receipt=str(destination / "physical.json"))
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                row.update(status="scoring_failed", reason=str(error))
                continue
            try:
                _budget(deadline)
                _, reopen, direct = export_bound_pose(
                    binding, asset["cad"], shared["template"], shared["blender"], pose, mesh, destination,
                    identity=f"L5_{ident}_{arm}_{phase}", comparison="sealed independent L5 prediction")
                row.update(readback_status=reopen["status"], readback_geometry=direct,
                           blender_file=str(destination / "posed_body.blend"),
                           readback_receipt=str(destination / "reload_report.json"))
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
                row.update(readback_status="failed", readback_reason=str(error))
    for arm in ARMS:
        record = candidates.get((arm, "crop_first"))
        if record is None:
            continue
        row = dict(pose_id=ident, arm=arm, phase="crop_first", **record)
        rows.append(row)
        if "failure" in record:
            row["status"] = "runtime_failed"
            continue
        try:
            _budget(deadline)
            mesh = Path(record["geometry"])
            check_hash(Path(record["pose"]), record["pose_sha256"])
            check_hash(mesh, record["geometry_sha256"])
            with np.load(mesh, allow_pickle=False) as geometry:
                row.update(status="scored", **measurements(geometry["joints"], geometry["vertices"],
                                                          label, meta["frames"][4:]))
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            row.update(status="scoring_failed", reason=str(error))
    return rows


def score_l5(args):
    """CLI entry point. An incomplete reveal is preserved and cannot be retried."""
    inputs = _public_inputs(args)
    document = _lock_document(args, inputs)
    protocol, _, catalogue, _, seals, _, _ = inputs
    if args.lock_only:
        _write_once(args.lock, document)
        return 0
    if not args.reveal or args.output is None:
        raise ValueError("An explicit reveal and a fresh --output are required")
    if read_json(args.lock) != document:
        raise ValueError("L5 score lock no longer matches its protocol, inputs, weights or scorer")
    if args.output.exists():
        raise ValueError("Independent scoring requires a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    if not verify_protocol(args.protocol, args.dataset, args.output / "start-receipt.json"):
        raise ValueError("L5 start gate must pass before the independent reveal")
    remaining = min(document["deadline_unix"] - time(), protocol["training"]["scoring_seconds"])
    if remaining <= 0:
        raise ValueError("The locked L5 total time allowance expired before the reveal")
    lock_sha = sha256(args.lock)
    claim = claim_reveal(LEDGER, seals, lock_sha)
    started = perf_counter()
    deadline = started + remaining
    write_json(args.output / "reveal.json", dict(status="claimed", path=str(claim), lock_sha256=lock_sha))
    try:
        cases = _opened_cases(args.independent_manifest, args.independent_manifest_sha256, seals)
        assets, shared = get_catalogue(catalogue, scope="independent")
        asset = assets["l5_sofa_holdout"]
        body = BodyModel(shared["template"])
        scene = frozen_scene(asset, shared["template"])
        pending = {}
        for case, folder in cases:
            ident = case["pose_id"]
            try:
                _budget(deadline)
                pending[ident] = _runtime_case(case, folder, asset, shared, document["selected"],
                                               args.output / ident, deadline, scene, body,
                                               protocol["augmentation"]["evaluation_only"])
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                pending[ident] = None
                write_json(args.output / f"{ident}-runtime-error.json", dict(reason=str(error)))
        write_json(args.output / "runtime-lock.json", {
            ident: sha256(args.output / ident / "runtime-pose-seal.json") if records is not None else None
            for ident, records in pending.items()})
        rows = []
        for case, folder in cases:
            ident = case["pose_id"]
            if pending[ident] is None:
                rows.extend(dict(pose_id=ident, arm=arm, phase=phase, status="runtime_failed")
                            for arm in ARMS for phase in (*PHASES, "crop_first"))
            else:
                rows.extend(_score_case(case, folder, asset, assets, shared, args.output / ident,
                                        pending[ident], deadline, scene))
        if _lock_document(args, _public_inputs(args)) != document or sha256(args.lock) != lock_sha:
            raise ValueError("Locked L5 scoring inputs changed during the reveal")
        check_hash(args.independent_manifest, args.independent_manifest_sha256)
        over_budget = perf_counter() >= deadline
        promote = promotion(rows, [case["pose_id"] for case, _ in cases], protocol["promotion"])
        if over_budget:
            for result in promote.values():
                result.update(pass_gate=False, scoring_budget_exhausted=True)
        completed = not over_budget and all(row["status"] == "scored" and row.get("readback_status") == "pass"
                                            for row in rows if row["phase"] in PHASES)
        result = dict(schema="azimuth-l5-score/1", status="scored" if completed else "incomplete",
                      registered=len(cases), rows=rows, promotion=promote, seconds=perf_counter() - started,
                      score_lock_sha256=lock_sha, blind_reveal_ledger=str(claim),
                      summary=score_summary(rows, len(cases)),
                      scoring_budget_exhausted=over_budget)
        write_json(args.output / "evaluation.json", result)
        write_json(args.output / "reveal.json", dict(status=result["status"], path=str(claim),
                                                    lock_sha256=lock_sha))
        return 0 if completed else 1
    except Exception as error:
        write_json(args.output / "reveal.json", dict(status="failed_after_claim", path=str(claim),
                                                    lock_sha256=lock_sha, reason=str(error)))
        raise
