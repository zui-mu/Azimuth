"""Run an offline single-furniture pose batch with a shared start and delivery ledger."""

import argparse
from collections import Counter
from hashlib import file_digest
from itertools import cycle
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .acceptance import StaticVerifier, support_equilibrium
from .body import ShapeBodyModel, save_shape_pose
from .geometry import OriginalMesh
from .hand_seed import dress_hands
from .node_b import read_triangular_obj
from .seeds import initial_poses
from .sketch import SCHEMA_PATH
from .solver import SolverConfig, _free_limb_seed, resolve_observation, solve
from .solver_core import sample_atlas
from .surface_parser import BodyReference, bind_surface_regions, parse_surfaces


def start_windows(budget, per_call):
    """Yield the current ledger offset and the remaining grant for this call."""
    used = 0
    while used < budget:
        limit = min(per_call, budget - used)
        actual = yield used, limit
        if not isinstance(actual, int) or not 0 <= actual <= limit:
            raise ValueError("Solver start count exceeds its allocated window.")
        used += actual


def failure_bucket(log):
    for reason in log["reasons"]:
        if reason == "original_cad_interference":
            return "cad"
    for label, prefix in (
        ("true_self_intersection", "new_body_self_intersection"),
        ("ground_penetration", "ground_penetration"),
        ("contact", "missing_contact:"),
        ("support", "support_equilibrium"),
        ("interaction", "interaction:"),
    ):
        if any(reason.startswith(prefix) for reason in log["reasons"]):
            return label
    return "joint_limits" if log["reasons"] else "other"


def _eligible_features(q, t, report, body, category):
    # A planted palm can carry no load in an unconstrained equilibrium. The
    # brace category requires a feasible distribution with each palm carrying weight.
    if category == "stand_brace":
        supports = [row for row in report["contacts"] if row["role"] == "support" and row["status"] == "pass"]
        groups = [f"{i}:{row['body_part']}" for i, row in enumerate(supports)]
        palm_minimum = {g: .025 for g in groups if g.endswith("_palm")}
        if not palm_minimum:
            return False, {"failed": ["interaction:no_support_palm"]}
        load = support_equilibrium(
            np.array(report["support"]["estimated_com_m"]),
            [p for row in supports for p in row["points_m"]],
            [n for row in supports for n in row["normals"]],
            groups=[g for g, row in zip(groups, supports, strict=True) for _ in row["points_m"]],
            minimum_loads=palm_minimum,
        )
        passed = load["status"] == "pass"
        return passed, {"minimum_palm_loads": palm_minimum, "palm_support": load,
                        "failed": [] if passed else ["interaction:palm_load_infeasible"]}
    if category == "squat":
        with torch.inference_mode():
            _, positions = body(torch.as_tensor(q), torch.as_tensor(t), mesh=False)
        joints = positions.numpy()
        thigh = joints[[4, 5]] - joints[[1, 2]]
        shin = joints[[7, 8]] - joints[[4, 5]]
        cosine = (thigh * shin).sum(axis=1) / (np.linalg.norm(thigh, axis=1) * np.linalg.norm(shin, axis=1))
        flex = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
        passed = bool(np.min(flex) >= 42)
        return passed, {"knee_flexion_deg": flex.tolist(),
                        "failed": [] if passed else ["interaction:insufficient_squat_flexion"]}
    return True, {}


def _body_reference(body):
    vertices = body.template.numpy() @ body.model_to_chair.numpy().T
    joints = body.rest_joints.numpy()
    hip = float(np.linalg.norm(joints[1] - joints[2]))
    arm = float(sum(np.linalg.norm(joints[b] - joints[a]) for a, b in ((16, 18), (18, 20))))
    return BodyReference(float(np.ptp(vertices[:, 2])), max(.28, hip + .12), .08, arm + .09)


def _known_contacts(proposal, semantics, cad, atlas, *, allow_thigh_touch=False):
    hypotheses = proposal["sketch"]["hypotheses"]
    if len(hypotheses) != 1:
        raise ValueError("Provide one proposal per routed sketch hypothesis.")
    options, reasons = resolve_observation(hypotheses[0]["contacts"], semantics, set(cad.regions),
                                          allow_thigh_touch=allow_thigh_touch)
    if len(options) != 1:
        return [], reasons or ["provide_one_proposal_per_contact_assignment"]
    return [dict(body_part=part, surface=surface, role=role, samples=atlas[part].tolist())
            for part, surface, role in options[0]], reasons


def _category_contacts(category, contacts):
    supports = {(edge["body_part"], edge["surface"]) for edge in contacts if edge["role"] == "support"}
    elevated = {part for part, surface in supports if surface != "ground"}
    feet = {"left_sole", "right_sole"}
    if category == "sit":
        return "pelvis" in elevated
    if category == "squat":
        return feet <= elevated and "pelvis" not in elevated
    grounded = {part for part, surface in supports if surface == "ground"}
    return (feet <= grounded and "pelvis" not in elevated
            and bool({"left_palm", "right_palm"} & elevated))


def _basic_pose(body, cad, contacts, axes, random, cache):
    """Randomize a coarse, contact-only native seed, with the published RNG."""
    key = (cad.sha256, tuple((c["body_part"], c["surface"], c["role"]) for c in contacts))
    if key not in cache:
        cache[key] = initial_poses(body, cad, contacts, [], max_starts=8)
    options = cache[key]
    if not options:
        return None
    variant = int(random.integers(len(options)))
    q, t = options[variant]
    q = dress_hands(body, cad, contacts, {"pose_observations": [], "view_axes": axes}, q, t, variant=variant)
    q = _free_limb_seed(q, contacts, variant, body.hand_mean.numpy())
    rotation_delta = random.uniform(-.05, .05, (21, 3)).astype(q.dtype)
    translation_delta = random.uniform(-.018, .018, 3).astype(t.dtype)
    q[1:22] += rotation_delta
    return (q, t + translation_delta), {
        "native_variant": variant, "joint_1_to_21_delta_native_rad": rotation_delta.tolist(),
        "translation_delta_native_m": translation_delta.tolist(),
    }


def _original_pose(body, q, t, yaw):
    if yaw == 0:
        return q, t
    axes = body.model_to_chair.numpy()
    pivot = body.rest_joints[0].numpy()
    native = axes.T @ Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ axes
    world_q = q.copy()
    world_q[0] = (Rotation.from_matrix(native) * Rotation.from_rotvec(q[0])).as_rotvec()
    return world_q, (native @ (t + pivot) - pivot).astype(t.dtype)


def _write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _row(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def _cad_arrays(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as mesh:
            return mesh["vertices"], mesh["faces"]
    return read_triangular_obj(path)


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(mesh_path, model_path, output, *, method, budget=96, seed=1103, betas=None, proposal_file=None):
    """Return a persisted batch record. Event timestamps begin before asset loading."""
    started = perf_counter()
    from .batch_dedup import deduplicate
    from .batch_proposals import proposals

    if method not in {"random", "structured", "image"} or not isinstance(budget, int) or budget < 1:
        raise ValueError("Expected a known method and a positive integer start budget.")
    if (method == "image") != (proposal_file is not None):
        raise ValueError("The image method requires an offline proposal manifest.")
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    source_hashes = {p.name: _digest(p) for p in sorted(source.glob("*.py"))
                     if p.name not in {"batch_sheet.py", "batch_conditions.py"}}
    schema_hash = _digest(SCHEMA_PATH)
    identity = {"mesh": str(mesh_path.resolve()), "mesh_sha256": _digest(mesh_path),
                "model": str(model_path.resolve()), "model_sha256": _digest(model_path),
                "proposal_manifest_sha256": _digest(proposal_file) if proposal_file else None,
                "source_sha256": source_hashes, "sketch_schema_sha256": schema_hash,
                "seed": seed, "budget": budget, "method": method,
                "cpu_threads": torch.get_num_threads(), "python": platform.python_version(),
                "frozen_max_iterations": 28, "structured_start_grant": 6, "training_runs": 0}
    _write_json(output / "run_input.json", identity)
    body = ShapeBodyModel(model_path, np.zeros(10) if betas is None else betas)
    verifier = StaticVerifier(body, allow_joint_folds=True, allow_intrinsic_toes=True)
    vertices, faces = _cad_arrays(mesh_path)
    parse_started = perf_counter()
    parsed = parse_surfaces(vertices, faces, body=_body_reference(body), ground_m=0.)
    _write_json(output / "surfaces.json", parsed)
    cad, semantics = bind_surface_regions(vertices, faces, parsed)
    cad_seconds = perf_counter() - parse_started
    plan_started = perf_counter()
    items = (json.loads(proposal_file.read_text(encoding="utf-8-sig")) if proposal_file
             else proposals(parsed, structured=method == "structured", seed=seed,
                            min_records=budget if method == "structured" else 0))
    if isinstance(items, dict):
        items = items["proposals"]
    if not items:
        raise ValueError("No compatible proposal for the detected furniture surfaces.")
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Proposal IDs must be unique.")
    _write_json(output / "proposals.json", items)
    proposal_seconds = perf_counter() - plan_started
    atlas = sample_atlas(body)
    semantics_by_patch = {patch["id"]: patch["semantic"] for patch in parsed["patches"]}
    candidates, contexts, seed_cache = [], {0: cad}, {}
    funnel, all_failures, exclusions = Counter(), Counter(), Counter()
    stream_unique_s, last_allocation, skipped = [], 0, 0
    windows = start_windows(budget, 1 if method == "random" else 6)
    offset, grant = next(windows)
    schedule = cycle(items) if method == "random" else iter(items)
    with (output / "attempts.jsonl").open("x", encoding="utf-8") as attempts, (
            output / "accepted.jsonl").open("x", encoding="utf-8") as events:
        for item in schedule:
            attempt_started = perf_counter()
            proposal_id, category = item["id"], item["category"]
            if category not in {"sit", "squat", "stand_brace"}:
                raise ValueError(f"Unsupported interaction category {category!r}.")
            yaw = float(item.get("yaw_deg", 0.))
            if not np.isfinite(yaw):
                raise ValueError("Expected a finite yaw in degrees.")
            if yaw not in contexts:
                rotated = Rotation.from_euler("z", -yaw, degrees=True).apply(cad.vertices)
                contexts[yaw] = OriginalMesh(rotated, cad.faces, cad.regions)
            active = contexts[yaw]
            axes = np.array(item["view_axes"], dtype=float)
            known, rejected = _known_contacts(item, semantics, active, atlas)
            if method == "image" and known and not _category_contacts(category, known):
                known, rejected = [], ["category_support_topology_mismatch"]
            cameras = item.get("view_cameras") if method == "image" else None
            if cameras and yaw:
                raise ValueError("Image proposals must use the registered CAD frame (yaw_deg=0).")
            config = SolverConfig(grant, 28, 1, fast_acceptance=True, retreat_image_directions=bool(cameras))
            extra = lambda q, t, report: _eligible_features(q, t, report, body, category)
            solved = None
            seed_receipt = None
            if known:
                if method == "random":
                    initial_seed = [seed, int(item.get("baseline", {}).get("seed", 0)), offset]
                    seeded = _basic_pose(body, active, known, axes,
                                         np.random.default_rng(initial_seed), seed_cache)
                    if seeded is not None:
                        initial, seed_receipt = seeded
                        seed_receipt["rng_entropy"] = initial_seed
                        solved = solve(body, verifier, active, None, semantics, axes, config=config,
                                       known_contacts=known, starting_pose=initial, extra_accept=extra)
                    else:
                        rejected = ["basic_initialization_unavailable"]
                else:
                    solved = solve(body, verifier, active, item["sketch"], semantics, axes,
                                   config=config, extra_accept=extra, view_cameras=cameras)
            if solved is None or not solved["starts_used"]:
                exclusions.update(rejected or [x["reason"] for x in solved["excluded"]]
                                  or ["condition_excluded"])
                _row(attempts, {"proposal_id": proposal_id, "starts": 0, "excluded": rejected or solved["excluded"],
                                "elapsed_s": perf_counter() - started})
                skipped += 1
                if skipped == len(items):
                    break
                continue
            skipped = 0
            actual = solved["starts_used"]
            if len(solved["logs"]) != actual:
                raise RuntimeError("Every charged start must have a frozen solver trace.")
            offered_start = None
            if solved["solutions"]:
                candidate, = solved["solutions"]
                offered_start = int(candidate.start.rsplit("/", 1)[-1]) if "/" in candidate.start else actual - 1
                q, t = _original_pose(body, candidate.q, candidate.t, yaw)
                report = verifier.evaluate(q, t, cad, known)
                action_pass, features = _eligible_features(q, t, report, body, category) if report["status"] == "pass" else (False, {})
                if action_pass:
                    candidate_id = f"{method}-{offset + offered_start + 1:03d}"
                    pose_file = candidate_id + ".npz"
                    certificate_file = candidate_id + ".json"
                    save_shape_pose(output / pose_file, q, t, body.betas.numpy())
                    _write_json(output / certificate_file, report)
                    with torch.inference_mode():
                        _, joints = body(torch.as_tensor(q), torch.as_tensor(t), mesh=False)
                    contacts = [dict(body_part=c["body_part"], surface=c["surface"], role=c["role"],
                                     semantic=semantics_by_patch.get(c["surface"], c["surface"]),
                                     points_m=c["points_m"], min_distance_mm=c["min_distance_mm"])
                                for c in report["contacts"] if c["status"] == "pass"]
                    event = {"id": candidate_id, "category": category, "proposal_id": proposal_id,
                             "start_id": candidate.start, "start_number": offset + offered_start + 1,
                             "pose": pose_file, "pose_sha256": _digest(output / pose_file),
                             "certificate": certificate_file, "certificate_sha256": _digest(output / certificate_file),
                             "contacts": contacts, "joints_m": joints.numpy().tolist(),
                             "variation": item.get("variation", {}), "yaw_deg": yaw,
                             "cad_pairs": report["cad"]["surface_pair_count"],
                             "inside_body_vertices": report["cad"]["inside_body_vertices"],
                             "inside_cad_vertices": report["cad"]["inside_cad_vertices"],
                             "blocking_self_pairs": report["self_intersection"]["new_pair_count"],
                             "cad_status": report["cad"]["status"], "checks": report["checks"],
                             "features": features, "accepted_s": perf_counter() - started}
                    candidates.append(event)
                    _row(events, event)
                    unique_now = deduplicate(candidates)["unique_pose_count"]
                    if unique_now > len(stream_unique_s):
                        stream_unique_s.append(event["accepted_s"])
                    print(candidate_id, category, f"{event['accepted_s']:.2f}s", flush=True)
                else:
                    funnel["independent_recheck"] += 1
                    _row(attempts, {"proposal_id": proposal_id, "start_id": candidate.start,
                                    "independent_recheck": report, "features": features})
            for index, log in enumerate(solved["logs"]):
                if index != offered_start:
                    funnel[failure_bucket(log)] += 1
                    all_failures.update(log["reasons"])
                    if log["self_scan_status"] == "not_checked":
                        all_failures["self_scan_short_circuited"] += 1
            _row(attempts, {"proposal_id": proposal_id, "category": category, "offset": offset,
                            "granted": grant, "starts": actual, "yaw_deg": yaw,
                            "explicit_seed": seed_receipt,
                            "logs": solved["logs"], "excluded": solved["excluded"], "timing": solved["timing"],
                            "call_s": perf_counter() - attempt_started, "elapsed_s": perf_counter() - started})
            last_allocation = offset + actual
            try:
                offset, grant = windows.send(actual)
            except StopIteration:
                break
    search_seconds = perf_counter() - started
    discovery = deduplicate(candidates)
    assert last_allocation == len(candidates) + sum(funnel.values()), "Unbalanced start funnel"
    assert identity["mesh_sha256"] == _digest(mesh_path) and identity["model_sha256"] == _digest(model_path)
    if _digest(SCHEMA_PATH) != schema_hash or any(
            _digest(source / name) != digest for name, digest in source_hashes.items()):
        raise RuntimeError("Research source changed during batch generation.")
    summary = {"method": method, "starts": last_allocation, "budget": budget, "seed": seed,
               "accepted_count": len(candidates), "dedup_merged": len(candidates) - discovery["unique_pose_count"],
               "funnel": dict(funnel), "all_failure_signals": dict(all_failures),
               "excluded_proposals": dict(exclusions), "parser_s": cad_seconds,
               "proposal_s": proposal_seconds, "search_and_delivery_s": search_seconds,
               "first_three_accepted_s": [row["accepted_s"] for row in candidates[:3]],
               "first_three_unique_s": stream_unique_s[:3],
               "timing": "cold request through NPZ and event publication; excludes optional rendering",
               **discovery, "elapsed_s": perf_counter() - started}
    _write_json(output / "summary.json", summary)
    print("BATCH_COMPLETE", method, last_allocation, len(candidates), discovery["unique_pose_count"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--smplx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("random", "structured", "image"), required=True)
    parser.add_argument("--proposal-manifest", type=Path)
    parser.add_argument("--budget", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1103)
    parser.add_argument("--betas", type=float, nargs=10)
    args = parser.parse_args()
    run(args.mesh, args.smplx, args.output, method=args.method, budget=args.budget, seed=args.seed,
        betas=args.betas, proposal_file=args.proposal_manifest)


if __name__ == "__main__":
    main()
