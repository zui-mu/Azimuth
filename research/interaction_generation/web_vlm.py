
"""Offline capture, deterministic scoring, and replay for the eight-image web VLM package."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from time import perf_counter

from .contact_readout.protocol import SLOTS, normalize
from .sketch import validate_sketch

_GROUPS = ("AH", "AA")
_COHORT_CONTROL = "new_single_view_frozen_witness"
_Q = 1 / math.sqrt(2.)
_SECTORS = {
    "up": (0., -1.), "down": (0., 1.), "left": (-1., 0.), "right": (1., 0.),
    "up_left": (-_Q, -_Q), "up_right": (_Q, -_Q),
    "down_left": (-_Q, _Q), "down_right": (_Q, _Q),
}
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
_CASE_FIELDS = {
    "id", "cohort", "image_sha256", "image_size", "cad", "regions", "semantic_regions",
    "camera", "view_axes", "betas", "dwpose_raw", "h_qualitative_direction_bins",
}


def _pairs(rows):
    value = {}
    for key, item in rows:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs)


def _write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def _hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _verified(path, expected):
    path = Path(path)
    if _hash(path) != expected:
        raise ValueError(f"Frozen SHA-256 does not match: {path}")
    return path


def _verified_receipt(receipt):
    return _verified(receipt["path"], receipt["sha256"])


def read_responses(path, ids):
    """Accept one verbatim, nonblank string per frozen image."""
    replies = _read(path)
    if not isinstance(replies, dict) or set(replies) != set(ids):
        raise ValueError("Response IDs must exactly match the eight frozen image IDs.")
    bad = [name for name, text in replies.items() if not isinstance(text, str) or not text.strip()]
    if bad:
        raise ValueError("Copy a verbatim nonblank response for " + ", ".join(bad))
    return replies


def direction_rows(sectors):
    """Encode coarse visible segment sectors without any manual pixel coordinates."""
    return [
        dict(view_id="main", segment=segment, direction_xy=list(_SECTORS[direction]),
             visibility="visible", confidence=.55)
        for segment, direction in sectors.items()
    ]


def _contact_options(key, row):
    part = key.removesuffix("_floor")
    surface, state = row["surface"], row["state"]
    if state == "unknown":
        return ()
    wants_support = row["load"] == "support" or (
        row["load"] == "unknown" and part in {"pelvis", "left_sole", "right_sole"}
    )
    positive = "support" if wants_support else "touch"
    roles = {
        "contact": (positive,), "clearance": ("clearance",), "ambiguous": (positive, "clearance"),
    }[state]
    return tuple(dict(
        body_parts=[part], surface_candidates=[surface], role=role,
        visibility="ambiguous" if state == "ambiguous" else row["visibility"], view_id="main",
    ) for role in roles)


def make_sketch(case, final, directions):
    """Preserve the historical bounded ambiguity order and explicit floor slots."""
    rows = [options for k in SLOTS if k in final if (options := _contact_options(k, final[k]))]
    branches = [
        dict(id=f"h{i}", contacts=list(reversed(choices)), pose_observations=directions)
        for i, choices in zip(range(8), product(*reversed(rows)))
    ]
    return validate_sketch(dict(
        schema_version=1, record_kind="image_observation", source="image", interaction_id=case["id"],
        views=[dict(view_id="main", image_size=case["image_size"], axes="x_right_y_down")],
        hypotheses=branches,
    ))


def _package_inputs(package):
    lock = _read(package / "package_manifest.json")
    _verified(package / "freedom-short.original.txt", lock["prompt_sha256"])
    images_path = _verified(package / "images.json", lock["images_manifest_sha256"])
    cases_path = _verified(package / "replay_inputs.json", lock["replay_inputs_sha256"])
    images, cases = _read(images_path), _read(cases_path)
    if len(images) != 8 or len(cases) != 8 or lock["expected_cases"] != 8:
        raise ValueError("The complete eight-image archive package is required.")
    ids = [row["id"] for row in images]
    if len(set(ids)) != 8 or not all(_ID.fullmatch(i) for i in ids):
        raise ValueError("The frozen manifest contains duplicate or unsafe IDs.")
    for image, case in zip(images, cases, strict=True):
        if set(case) != _CASE_FIELDS or any(
            image[k] != case[k] for k in ("id", "image_sha256", "image_size", "cohort")
        ):
            raise ValueError(f"Unpaired or non-isolated solver fields for {image['id']}")
        local = (package/image["image"]).resolve()
        if not local.is_relative_to(package/"images"):
            raise ValueError(f"Unexpected image location: {local}")
        _verified(local, image["image_sha256"])
    return lock, images, cases


def _predict(images, responses, output):
    transcripts = output/"transcripts"
    transcripts.mkdir()
    predictions = []
    for image in images:
        name = image["id"]
        raw = responses[name]
        exact = raw.encode("utf-8")
        with (transcripts/(name+".txt")).open("xb") as stream:
            stream.write(exact)
        value = normalize(raw)
        predictions.append(dict(id=name, image_sha256=image["image_sha256"], status="ok",
                                transcript_sha256=sha256(exact).hexdigest(), **value))
    _write(output/"predictions.json", predictions)
    return predictions


def _score(output, lock):
    from .contact_readout.scoring import evaluate

    # This is the only reader of scoring labels. Invoke it only after the VLM
    # and solver artifacts are persisted.
    reference = _verified_receipt(lock["scoring_references"])
    predictions = _read(output/"predictions.json")
    refs = _read(reference)
    if refs.get("expected_edges") != {"physical": 33, "visual": 34}:
        raise ValueError("Unexpected fixed contact denominators.")
    report = evaluate(predictions, refs)
    if report["totals"]["final"]["physical"]["edges"] != lock["expected_physical_edges"]:
        raise ValueError("A frozen physical edge was lost.")
    out = output/"scores"
    out.mkdir()
    _write(out/"summary.json", {k: v for k, v in report.items() if k != "per_case"}
           | {"references_sha256": _hash(reference)})
    with (out/"per_case.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in report["per_case"]:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def _native(value):
    # The research solver may log NumPy scalars or a vector in an upper-body trial.
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(v) for v in value]
    if hasattr(value, "tolist"):
        return _native(value.tolist())
    return value


def _solver():
    import importlib
    import numpy as np
    import torch
    from . import seated_bridge, solver
    from .acceptance import StaticVerifier
    from .body import ShapeBodyModel, save_shape_pose
    from .geometry import OriginalMesh
    from .image_directions import dwpose_directions, project_cad_triangles
    from .node_b import read_triangular_obj

    modules = [seated_bridge, solver]
    for name in ("seated_foundation", "seated_wrist_bridge", "acceptance", "geometry", "body",
                 "image_directions", "seeds", "solver_core", "sketch", "thigh_contact"):
        modules.append(importlib.import_module(f"{__package__}.{name}"))
    torch.set_num_threads(1)
    modules.append(importlib.import_module("azimuth.body"))
    return dict(np=np, torch=torch, modules=modules, bridge=seated_bridge.solve, frozen=solver.solve,
                config=solver.SolverConfig, body=ShapeBodyModel, verifier=StaticVerifier,
                save_pose=save_shape_pose, mesh=OriginalMesh, read_obj=read_triangular_obj,
                auto=dwpose_directions, project_cad=project_cad_triangles)


def _replay(cases, predictions, output, lock, deps):
    np, torch = deps["np"], deps["torch"]
    model = _verified_receipt(lock["model"])
    ctx = {}
    compact = []
    for case, prediction in zip(cases, predictions, strict=True):
        name = case["id"]
        betas = tuple(case["betas"])
        if len(betas) != 10 or not np.isfinite(betas).all():
            raise ValueError(f"Invalid frozen target shape for {name}")
        # The existing archived-AI thigh-touch verifier is opt-in. Controls
        # remain on the previously frozen, non-seated solver.
        thigh = case["cohort"] == "archived_ai"
        if (betas, thigh) not in ctx:
            body = deps["body"](model, np.asarray(betas, dtype=np.float32))
            verifier = deps["verifier"](body, allow_joint_folds=True, allow_intrinsic_toes=True,
                                        allow_thigh_contacts=thigh)
            ctx[betas, thigh] = (body, verifier)
        body, verifier = ctx[betas, thigh]
        vertices, faces = deps["read_obj"](_verified_receipt(case["cad"]))
        cad = deps["mesh"](vertices, faces, case["regions"])
        projected = deps["project_cad"](vertices, faces, case["camera"])
        with np.load(_verified_receipt(case["dwpose_raw"]), allow_pickle=False) as raw:
            auto, drops = deps["auto"](raw["xy"], raw["scores"], case["image_size"], raw["bbox"],
                                      cad_triangles_xy=projected, view_id="main")
        h_directions = direction_rows(case["h_qualitative_direction_bins"])
        control = case["cohort"] == _COHORT_CONTROL
        solve = deps["frozen"] if control else deps["bridge"]
        lane = "frozen_nonseated_control" if control else "seated_bridge_entry"
        cfg = deps["config"](max_starts=8, max_iterations=28, max_solutions=1,
                             fast_acceptance=True, retreat_image_directions=True,
                             allow_thigh_touch=thigh)
        for group in _GROUPS:
            directions = h_directions if group == "AH" else auto
            folder = output/"cells"/name/group
            folder.mkdir(parents=True, exist_ok=False)
            sketch = make_sketch(case, prediction["final"], directions)
            _write(folder/"sketch.json", sketch)
            t0 = perf_counter()
            result = solve(body, verifier, cad, sketch, case["semantic_regions"], case["view_axes"],
                           config=cfg, view_camera=case["camera"])
            hits = result["solutions"]
            candidate = hits[0] if hits else result["diagnostic"]
            receipt = dict(id=name, group=group, display_group="/".join(group),
                           contact_source="normalized_web_transcript",
                           direction_source="qualitative_visual_sectors" if group=="AH" else "frozen_dwpose",
                           lane=lane, status=result["status"], candidate_accepted=bool(hits), starts=result["starts_used"],
                           seconds=perf_counter()-t0, direction_count=len(directions),
                           direction_drops=drops if group=="AA" else {}, allow_thigh_touch=thigh,
                           solver_config=asdict(cfg), direction_used=result.get("direction_used"),
                           layered=result.get("layered", False),
                           logs=result["logs"], upper_logs=result.get("upper_logs", []),
                           excluded=result["excluded"], timing=result["timing"])
            if result["status"] == "partial_intent" and hits:
                raise ValueError("A partial intent cannot contain an accepted solution.")
            if candidate is not None:
                pose, geom = folder/"pose.npz", folder/"geometry.npz"
                deps["save_pose"](pose, candidate.q, candidate.t, body.betas.numpy())
                with torch.inference_mode():
                    xyz, j = body(torch.from_numpy(candidate.q), torch.from_numpy(candidate.t))
                np.savez_compressed(geom, vertices=xyz.numpy(), joints=j.numpy(), faces=body.faces)
                report = candidate.report
                receipt.update(candidate_kind="accepted" if hits else "diagnostic",
                               selected_start=candidate.start,
                               pose_sha256=_hash(pose), geometry_sha256=_hash(geom),
                               checks=report["checks"], cad=report["cad"], contacts=report["contacts"],
                               self_intersection=report["self_intersection"], features=candidate.features)
            _write(folder/"result.json", _native(receipt))
            compact.append({k: receipt[k] for k in ("id", "group", "lane", "status", "candidate_accepted",
                                                   "starts", "seconds", "direction_source")})
            print(name, group, receipt["status"], flush=True)
    return compact


def run(package, response_file=None, *, out=None, fixture=False, score_only=False):
    t0 = perf_counter()
    package = Path(package).resolve()
    lock, images, cases = _package_inputs(package)
    if fixture:
        if response_file is not None:
            raise ValueError("Fixture mode uses only the hash-locked historical local transcripts.")
        response_file = _verified_receipt(lock["archived_fixture_transcripts"])
    elif response_file is None:
        response_file = package/"web_vlm_responses.json"
    response_file = Path(response_file).resolve()
    responses = read_responses(response_file, [row["id"] for row in images])
    response_sha = _hash(response_file)
    if not fixture and response_sha == lock["archived_fixture_transcripts"]["sha256"]:
        raise ValueError("Use --fixture for the archived local transcripts.")
    scope = "archived_local_fixture_not_web" if fixture else "manual_web_transcript"
    root = package/"runs"
    dest = Path(out).resolve() if out else (
        root / (("fixture-" if fixture else "web-")+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    )
    if dest == root or not dest.is_relative_to(root):
        raise ValueError("Select a fresh output directory under web-vlm/runs.")
    deps = None if score_only else _solver()
    module_dir = Path(__file__).parent
    sources = {Path(__file__).name: _hash(__file__)}
    for name in ("interaction_sketch.schema.json", "contact_readout/protocol.py", "contact_readout/scoring.py"):
        sources[name] = _hash(module_dir/name)
    if deps:
        sources.update({m.__name__: _hash(m.__file__) for m in deps["modules"]})
    dest.mkdir(parents=True, exist_ok=False)
    receipt = dict(scope=scope, response_path=response_file.as_posix(), responses_sha256=response_sha,
                   package_manifest_sha256=_hash(package/"package_manifest.json"),
                   model_sha256=lock["model"]["sha256"], source_sha256=sources,
                   live_model_calls=0, training_runs=0, groups=list(_GROUPS), score_only=score_only,
                   cases=len(images), fixture=fixture)
    _write(dest/"run_input.json", receipt)
    try:
        predictions = _predict(images, responses, dest)
        results = [] if score_only else _replay(cases, predictions, dest, lock, deps)
        if not score_only and len(results) != 16:
            raise ValueError("The offline replay must account for all 16 cells.")
        if deps and any(_hash(m.__file__) != sources[m.__name__] for m in deps["modules"]):
            raise ValueError("A replay module changed during the run.")
        scoring = _score(dest, lock)
    except Exception as error:
        _write(dest/"failure.json", {"error_type": type(error).__name__, "error": str(error),
                                   "elapsed_s": perf_counter()-t0})
        raise
    _write(dest/"summary.json", {**receipt, "elapsed_s": perf_counter()-t0, "cells": results,
          "contact_physical": {stage: scoring["totals"][stage]["physical"] for stage in ("parsed","final")}})
    print(dest, flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fixture", action="store_true", help="Use the archived local transcripts as a test fixture.")
    parser.add_argument("--score-only", action="store_true", help="Run deterministic scoring without invoking a solver.")
    args = parser.parse_args()
    run(args.package, args.responses, out=args.out, fixture=args.fixture, score_only=args.score_only)


if __name__ == "__main__":
    main()
