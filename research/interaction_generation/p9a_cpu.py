"""P9A's CPU-only input export and independent certificate replay."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import igl
import numpy as np

from . import p6b_runtime as runtime
from .body import ShapeBodyModel, load_shape_pose, save_shape_pose
from .boundary_funnel import BoundaryDecision, analyze, decode
from .dual_track_evaluator import evaluate
from .hand_seed import _ARMS, _PALM_CLEARANCE_M, _apply_arm, _gaps, _hand_template
from .p4_stage2_pilot import AUDIT, _load_scorer, _pose_sha, _read, _sha
from .p4_stage21_pilot import configure_threads
from .p5b_route_a import COCO, POINT_NAMES, filtered
from .p5c_proposals import macro_check
from .p6b_kit import ACTION, table_inputs
from .p6b_slice import _read_intent
from .p6c_seeding import image_arm_directions
from .p7b_shadow_audit import _measure_area, _measure_fold
from .p8a_pool import P6C, P6F, PROCEDURAL, _atomic, _load_runtime_context
from .p8a_reach import _frames, _loo


P8A = AUDIT / "p8a-joint-reachability-20261202T021649Z"
AUTOPSY = AUDIT / "p8a-autopsy-and-p9a-preflight-20261202T054048Z" / "cad-autopsy.json"
SOURCES = ("p6c", "set_01")
SHAPES = ("neutral", "short_slender")
PARTS = ("left_palm", "right_palm", "left_sole", "right_sole")
DEFAULT = "loo_weighted_2d"
VARIANTS = (DEFAULT, "full_2d_equal", "weak_wrist_2d")
SEEDS = tuple(f"seed_{i}" for i in range(4))
WARM = "seed_warm_p8a_fixed"
MAIN_METHODS = ("baseline", "P8A_fixed", "P9A_raw", "P9A_P5D_polish")


def _atomic_npz(path, **arrays):
    if any(np.asarray(a).dtype.kind not in "fiu" or not np.isfinite(a).all()
           for a in arrays.values()):
        raise ValueError("P9A solver inputs must be finite numeric arrays.")
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def _observed_arrays(context):
    cameras = context["cameras"]
    views = [c["id"] for c in cameras]
    admitted = {g["view"] for g in context["gate_views"] if g["global_metrics"]}
    data = filtered(cameras, {v: context["detector"][v] if v in admitted else None for v in views})
    uv = np.zeros((3, 55, 2), dtype=np.float32)
    weight = np.zeros((3, 55), dtype=np.float32)
    reliability = np.zeros_like(weight)
    for i, view in enumerate(views):
        if data[view] is None:
            continue
        pixels, confidence, _ = data[view]
        for key, joint in COCO.items():
            if confidence[key] <= 0 or not np.isfinite(pixels[key]).all():
                continue
            uv[i, joint], weight[i, joint] = pixels[key], confidence[key]
            evidence = context["image_consistency"][POINT_NAMES[key]]
            support = context["points"][str(key)].get("support") or ()
            support_weight = len(support) / len(views) if support else .25
            if support and view not in support:
                support_weight *= .25
            reliability[i, joint] = _loo(evidence, views)["reliability"] * support_weight
    return uv, weight, reliability


def _fixed_pose(model, cad, case, context, online, expected):
    """Reproduce the audited normal-only intervention with no solver or scorer."""
    name = online["arms"]["new"]["selected"]
    receipt = _read(case / "online-candidates" / f"{name}.json")
    path = case / receipt["pose_files"]["start"]
    if _sha(path) != receipt["pose_file_sha256"]["start"]:
        raise ValueError("P8A selected seed changed.")
    q, t, betas = load_shape_pose(path)
    if _pose_sha(q, t) != receipt["post_cleanup_sha256"]:
        raise ValueError("P8A post-cleanup pose changed.")
    body = ShapeBodyModel(model, betas)
    rest = body.rest_joints.numpy().astype(float)
    frames, joints = _frames(body, q, t)
    targets = [joints[i].copy() for i in (20, 21)]
    graph = {s["body_part"]: s for s in context["graph"]}
    hands = [_hand_template(body, rest, i, graph[part]["samples"])
             for i, part in enumerate(PARTS[:2])]
    increments = []
    for _ in range(3):
        vertices, _ = decode(body, q, t)
        step = []
        for i, ((shoulder, elbow, wrist), hand, part) in enumerate(
                zip(_ARMS, hands, PARTS[:2], strict=True)):
            _, signed, footprint = _gaps(cad, graph[part]["surface"], vertices[hand.indices])
            exposed = hand.clearance[footprint[hand.clearance]]
            if not len(exposed):
                step.append(None)
                continue
            # Match the exact mm roundtrip used in the read-only autopsy.
            gap_mm = 1000. * float(signed[exposed].min())
            lift = float(np.clip(_PALM_CLEARANCE_M - gap_mm * .001, -.025, .045))
            targets[i][2] += lift
            step.append(lift * 1000)
            _apply_arm(q, _ARMS[i], frames[body.parents[shoulder-1]], rest, joints[shoulder],
                       targets[i], joints[elbow] - joints[shoulder], frames[wrist], True)
        increments.append(step)
    digest = _pose_sha(q, t)
    if digest != expected["pose_sha256"]:
        raise ValueError(f"P8A fixed pose differs from archived autopsy: {digest}")
    return q, t, dict(seed_path=str(path), pose_sha256=digest,
                     signed_normal_correction_by_iteration_mm=increments)


def _prepare(out, source, shape, model, cad, assets):
    started = perf_counter()
    case = P8A / source / shape
    dest = out / "cases" / source / shape
    lock = dest / "input-receipt.json"
    file = dest / "input.npz"
    if lock.is_file():
        receipt = _read(lock)
        if receipt["input_sha256"] != _sha(file):
            raise ValueError(f"Prepared input file changed: {file}")
        return receipt
    protocol_sha = _sha(P8A / "protocol.json")
    _, context, _ = _load_runtime_context(case, protocol_sha)
    context["points"] = {str(k): v for k,v in context["points"].items()}
    online = _read(case / "online-sealed.json")
    if online["protocol_sha256"] != protocol_sha or _read(case/"online-complete.json")["sha256"] != _sha(case/"online-sealed.json"):
        raise ValueError("P8A online receipt changed.")
    meta = _read(case / "meta.json")
    if any(_sha(Path(image)) != digest for image,digest in meta["rgb_sha256"].items()):
        raise ValueError("An archived RGB source changed.")
    prior = _read(AUTOPSY)["groups"][f"{source}/{shape}"]["detailed"]["selected"]
    warm_q, warm_t, warm = _fixed_pose(model,cad,case,context,online,prior["legacy_lift_counterfactual"])
    with np.load(case/"pool-poses.npz",allow_pickle=False) as data:
        q,t,betas = data["raw_q"],data["raw_t"],data["betas"]
    runtime = online["arms"]["baseline"]
    if _pose_sha(q,t) != next(r["pose_sha256"] for r in runtime["candidates"] if r["name"]=="raw"):
        raise ValueError("P8A raw input differs from baseline front end.")
    uv, weight, reliability = _observed_arrays(context)
    graph = {c["body_part"]: c for c in context["graph"]}
    top = cad.triangles[list(cad.regions["table_top"])].reshape(-1,3)
    if set(graph) != set(PARTS) or np.ptp(top[:,2]) > 1.e-6:
        raise ValueError("Expected bilateral runtime foot and palm supports on a flat table.")
    for part in PARTS:
        edge = graph[part]
        if edge["role"] != "support" or edge["surface"] != ("table_top" if part.endswith("palm") else "ground"):
            raise ValueError("Runtime support surface differs from P9A input contract.")
    cameras = context["cameras"]
    dest.mkdir(parents=True,exist_ok=True)
    _atomic_npz(file, q=q,t=t,betas=betas,uv=uv,confidence=weight,loo_reliability=reliability,
                K=np.asarray([c["K"] for c in cameras],np.float32),
                R=np.asarray([c["R"] for c in cameras],np.float32),
                camera_t=np.asarray([c["t"] for c in cameras],np.float32),
                tabletop_lo_xy=top[:,:2].min(axis=0).astype(np.float32),
                tabletop_hi_xy=top[:,:2].max(axis=0).astype(np.float32),
                tabletop_z=np.asarray(top[0,2],np.float32), warm_q=warm_q,warm_t=warm_t,
                **{p:np.asarray(graph[p]["samples"],np.int64) for p in PARTS})
    cost = {k:runtime["cost"][k] for k in ("loading_s","dwpose_s","image_gate_s","keypoint_fusion_s","coarse_fit_s")}
    cost["shared_registration_reserved_s"] = runtime.get("shared_registration_reserved_s",0.)
    historical_frontend_s = sum(cost.values())
    prepare_s = perf_counter()-started
    receipt = dict(source=source,shape=shape,input_sha256=_sha(file),p8a_protocol_sha256=protocol_sha,
                   context_sha256=_sha(case/"context.json"), raw_source_sha256=_sha(case/"pool-poses.npz"),
                   raw_pose_sha256=_pose_sha(q,t), warm=warm,assets=assets,
                   historical_frontend_components_s=cost,historical_frontend_s=historical_frontend_s,
                   prepare_s=prepare_s,frontend_charged_s=prepare_s+historical_frontend_s,
                   views=[c["id"] for c in cameras], valid_observations_by_view=(weight>0).sum(axis=1).tolist(),
                   loo_rule="P8A max held-out drift reliability × support count / 3 × 0.25 outside support; 0.25 support factor if missing")
    _atomic(lock,receipt)
    print(source,shape,"prepared",receipt["input_sha256"],flush=True)
    return receipt


def _pose_lock(folder, seed, row):
    if seed not in (*SEEDS, WARM):
        raise ValueError(f"Invalid GPU seed identifier: {seed}")
    name = f"{seed}.npz"
    if row.get("file",name) != name:
        raise ValueError(f"Unexpected GPU seed file: {row.get('file')}")
    target = folder / name
    digest = row.get("file_sha256",row.get("sha256"))
    if not target.is_file() or target.is_symlink() or _sha(target) != digest:
        raise ValueError(f"GPU seed hash mismatch: {target}")
    return target


def _load_run(folder, variant, protocol_hash, input_hash, expected_betas, warm):
    sealed = folder / "sealed.json"
    summary = _read(sealed)
    if (summary.get("protocol_sha256") != protocol_hash or
            summary.get("input_sha256") != input_hash or summary.get("variant") != variant):
        raise ValueError(f"GPU selection has the wrong input, protocol or variant: {sealed}")
    selected = summary.get("selected_id", summary.get("selected"))
    if selected is not None and selected not in SEEDS:
        raise ValueError(f"GPU selection picked an unknown or warm seed: {sealed}")
    rows = summary.get("seeds", ())
    by_id = (rows if isinstance(rows, dict)
             else {r.get("seed_id", r.get("id", r.get("seed"))): r for r in rows})
    expected = set(SEEDS) | ({WARM} if warm else set())
    if set(by_id) != expected:
        raise ValueError(f"GPU run did not seal exactly {sorted(expected)}: {sealed}")
    digests, completed, eligible = {}, set(), set()
    for seed, row in by_id.items():
        if row.get("status") == "error":
            if (not isinstance(row.get("error"),str) or not row["error"]
                    or (folder/f"{seed}.npz").exists()):
                raise ValueError(f"Invalid registered GPU error for {seed}: {sealed}")
            continue
        if row.get("status") != "completed":
            raise ValueError(f"Invalid optimizer status for {seed}: {sealed}")
        path = _pose_lock(folder, seed, row)
        digests[path.name] = _sha(path)
        completed.add(seed)
        if seed in SEEDS and row["metrics"]["terminal_eligible"]:
            eligible.add(seed)
        q,t,betas = load_shape_pose(path)
        if not np.array_equal(betas, expected_betas):
            raise ValueError(f"GPU output shape differs: {path}")
        if row.get("pose_sha256") and row["pose_sha256"] != _pose_sha(q,t):
            raise ValueError(f"GPU pose hash mismatch: {path}")
    ranked = summary["ranked_ids"]
    if (set(ranked)!=eligible or len(ranked)!=len(eligible)
            or selected!=(ranked[0] if ranked else None)
            or summary.get("selected_sha256") != digests.get(f"{selected}.npz")):
        raise ValueError(f"GPU selection or its file hash contradicts the sealed ranking: {sealed}")
    trace = summary["trace"]
    trace_file = folder/"trace.npz"
    if trace["file"] != trace_file.name or trace_file.is_symlink() or _sha(trace_file) != trace["sha256"]:
        raise ValueError(f"GPU trajectory hash mismatch: {trace_file}")
    trace_steps = {}
    with np.load(trace_file,allow_pickle=False) as states:
        columns = list(trace["columns"])
        if (set(states.files) != {"columns",*completed} or states["columns"].tolist() != columns
                or not columns or columns[0] != "step" or not {"common_energy","self"} <= set(columns)):
            raise ValueError(f"GPU trajectory has unexpected fields: {trace_file}")
        for seed in completed:
            row = by_id[seed]
            steps = states[seed]
            if (steps.ndim != 2 or steps.shape[1] != len(columns) or not len(steps)
                    or not np.isfinite(steps).all() or steps[0,0] != 0 or steps[-1,0] != row["steps"]
                    or np.any(np.diff(steps[:,0]) <= 0)):
                raise ValueError(f"GPU trajectory is incomplete for {seed}: {trace_file}")
            if steps[-1,columns.index("common_energy")] != float(row["energy"]):
                raise ValueError(f"GPU terminal energy differs from its trajectory: {seed}")
            if steps[-1,columns.index("self")] != float(row["self_proxy"]):
                raise ValueError(f"GPU terminal self proxy differs from its trajectory: {seed}")
            trace_steps[seed] = steps[:,0].tolist()
    digests[trace_file.name] = trace["sha256"]
    return dict(folder=folder, summary=summary, selected=selected, rows=by_id,
                sealed_sha256=_sha(sealed),payload_sha256=digests,trace_steps=trace_steps)


def _intent_controls(case, primary, receipt, protocol_hash, input_hash, betas):
    if (not receipt["passed"] or receipt["selected"] != primary["selected"]
            or receipt["reference_hashes"] != primary["payload_sha256"]):
        raise ValueError(f"GPU negative-control receipt differs from the primary seal: {case}")
    for mode in ("removed","replaced"):
        root = case/"negative-controls"/mode
        row = receipt["by_control"][mode]
        replay = _load_run(root/"gpu", DEFAULT, protocol_hash, input_hash, betas,warm=True)
        if (not all(row[k] for k in ("passed","same_input","same_selection"))
                or _sha(root/"input.npz") != input_hash
                or replay["selected"] != primary["selected"]
                or replay["payload_sha256"] != primary["payload_sha256"]
                or any(replay["summary"].get(k) != primary["summary"][k]
                       for k in ("model_sha256","sdf_sha256","cad_sha256"))
                or {k:v["status"] for k,v in replay["rows"].items()}
                != {k:v["status"] for k,v in primary["rows"].items()}):
            raise ValueError(f"GPU independent-intent negative control failed: {root}")


def _sealed_panel(out, model_sha):
    """Validate every primary and ablation GPU selection before any intent file is opened."""
    protocol = out/"protocol.json"
    digest = _sha(protocol)
    if digest != (out/"protocol.sha256").read_text(encoding="utf-8-sig").strip():
        raise ValueError("The P9A protocol digest differs from the pre-registration lock.")
    spec = _read(protocol)
    if spec["assets"]["model_sha256"] != model_sha:
        raise ValueError("Frozen CPU body model differs from the protocol.")
    if spec["budget"]["polish"] != {
            "iterations":runtime.ITERATIONS, "p5f":"all OFF", "soft_seconds":runtime.CASE_SECONDS}:
        raise ValueError("P5D budget differs from the protocol.")
    if any(asdict(runtime.OFF).values()):
        raise ValueError("P5F research features must be off for P9A.")
    controls = _read(out/"negative-controls.json")
    if controls["protocol_sha256"] != digest or not controls["passed"]:
        raise ValueError("GPU negative intent controls must pass under the locked protocol.")
    runs = {}
    total_steps = spec["gpu"]["optimization"]["steps"]
    stride = spec["gpu"]["trace"]["stride"]
    trace_steps = [*range(0,total_steps,stride),total_steps]
    for source in SOURCES:
        for shape in SHAPES:
            case = out/"cases"/source/shape
            input_hash = _sha(case/"input.npz")
            if input_hash != spec["assets"]["shape_inputs_sha256"][f"{source}/{shape}"]:
                raise ValueError(f"Prepared runtime input differs: {case}")
            with np.load(case/"input.npz", allow_pickle=False) as archive:
                betas = archive["betas"]
            prepared = _read(case/"input-receipt.json")
            cad_sha = prepared["assets"]["cad"]["cad_geometry_sha256"]
            variants = VARIANTS if source=="set_01" else (DEFAULT,)
            runs[source,shape] = {
                v:_load_run(case/"gpu"/v,v,digest,input_hash,betas,warm=v==DEFAULT)
                for v in variants}
            for run in runs[source,shape].values():
                if (run["summary"]["model_sha256"] != model_sha or
                        run["summary"]["sdf_sha256"] != spec["assets"]["sdf_sha256"]
                        or run["summary"]["cad_sha256"] != cad_sha):
                    raise ValueError(f"GPU model, SDF or SDF CAD differs from the protocol: {case}")
                if any(steps!=trace_steps for steps in run["trace_steps"].values()):
                    raise ValueError(f"GPU seed did not reach the locked step count: {case}")
            _intent_controls(case,runs[source,shape][DEFAULT],controls["cases"][f"{source}/{shape}"],
                             digest,input_hash,betas)
    return digest,runs


def _baseline(archived):
    online = _read(archived/"online-sealed.json")
    baseline = online["arms"]["baseline"]
    name = baseline["selected"]
    trial = _read(archived/"online-candidates"/f"{name}.json")
    pose = archived/trial["pose_files"]["final"]
    anchor = archived/trial["pose_files"]["before_cleanup"]
    if (_sha(pose) != trial["pose_file_sha256"]["final"] or
            _sha(anchor) != trial["pose_file_sha256"]["before_cleanup"]):
        raise ValueError("An archived baseline endpoint changed.")
    q,t,_ = load_shape_pose(pose)
    if _pose_sha(q,t) != trial["final_sha256"] or trial["final_sha256"] != online["selected_sha256"]["baseline"]:
        raise ValueError("An archived baseline endpoint does not match its selection.")
    return dict(path=pose, decision=BoundaryDecision(**trial["decision"]),
                anchor=load_shape_pose(anchor)[:2], runtime_wall_s=online["charged_seconds"]["baseline"],
                historical_runtime_failure=baseline["first_failed_layer"])


def _optimizer_metrics(row):
    metrics = row.get("metrics", {})
    energy = row.get("energy", row.get("final_energy", metrics.get("total_energy")))
    self_proxy = row.get("self_proxy", metrics.get("self_proxy", metrics.get("self")))
    return dict(final_energy=energy, self_proxy=self_proxy, seed_seal=row)


def _gpu_time(run):
    folder, summary = run["folder"], run["summary"]
    launch = _read(folder/"launch.json") if (folder/"launch.json").is_file() else {}
    for field in ("protocol_sha256", "input_sha256"):
        if summary.get(field) is not None and launch and launch.get(field) != summary[field]:
            raise ValueError(f"GPU launch and optimizer receipts disagree on {field}: {folder}")
    if (launch.get("seal_sha256") is not None
            and launch["seal_sha256"] != run["sealed_sha256"]):
        raise ValueError(f"GPU launch receipt points to another optimizer seal: {folder}")
    timing = summary.get("timing", {})
    total = launch.get("total_process_wall_s")
    internal = timing.get("total_wall_seconds")
    warm_row = run["rows"].get(WARM)
    warm_total = timing.get("warm_seconds")
    warm_seed = (None if warm_row is None else
                 warm_row.get("timing", {}).get("total_seconds"))
    for seconds in (total, internal, warm_total, warm_seed):
        if seconds is not None and (not np.isfinite(seconds) or seconds < 0.):
            raise ValueError(f"Invalid GPU timing in {folder}")
    if warm_total is not None and warm_seed is not None and abs(warm_total-warm_seed)>1.e-6:
        raise ValueError(f"GPU warm stage and seed elapsed time disagree: {folder}")
    warm_seconds = None if warm_row is None else (warm_total if warm_total is not None else warm_seed)
    if total is not None and warm_seconds is not None and warm_seconds>total:
        raise ValueError(f"Warm elapsed time exceeds process wall time: {folder}")
    comparable = total is not None and (warm_row is None or warm_seconds is not None)
    return dict(total_process_wall_s=total, warm_seconds=warm_seconds,
                internal_gpu_wall_s=internal, pure_k4_seconds=timing.get("pure_k4_seconds"),
                primary_charged_s=total-(warm_seconds or 0.) if comparable else None,
                warm_excluded_from_primary_time=comparable)


def _describe_endpoint(path, body, cad, graph, anchor, **metadata):
    started = perf_counter()
    q,t,betas = load_shape_pose(path)
    if not np.array_equal(betas, body.betas.numpy()):
        raise ValueError(f"CPU pose shape contract differs: {path}")
    decision = analyze(body,cad,q,t,graph,runtime.SPEC)
    return dict(path=path,anchor=anchor,decision=decision,boundary_elapsed_s=perf_counter()-started,**metadata)


def _polish(label, endpoint, root, cad, verifier, ctx, scorer, remaining_s=None):
    start = perf_counter()
    input_q,input_t,_ = load_shape_pose(endpoint["path"])
    if remaining_s is not None and remaining_s<=0.:
        return dict(path=None, anchor=(input_q,input_t),decision=endpoint["decision"],
                    polish=dict(failure="total_budget_exhausted"),polish_wall_s=perf_counter()-start,
                    input_seed=endpoint["input_seed"],parent_gpu_pose_sha256=_pose_sha(input_q,input_t))
    folder = root / label
    source_digest = _sha(endpoint["path"])
    seal = folder/"polish-seal.json"
    if seal.is_file():
        saved = _read(seal)
        target = folder/f"{label}-final.npz" if saved["final_file_sha256"] else None
        if (saved["input_file_sha256"] != source_digest or
                (target is not None and saved["final_file_sha256"] != _sha(target))):
            raise ValueError(f"Polish receipt mismatch: {seal}")
        return dict(**saved["telemetry"], path=target, anchor=(input_q,input_t),
                    decision=BoundaryDecision(**saved["telemetry"]["polish"]["boundary"]))
    folder.mkdir(exist_ok=False)
    points = {int(k):v for k,v in ctx["points"].items()}
    deadline = float("inf") if remaining_s is None else start+max(0.,remaining_s)
    trial, selected = runtime._runtime_trial(
        label, (input_q,input_t), verifier.body, cad, verifier, ctx["graph"], ctx["cameras"],
        ctx["observations"], scorer, folder, deadline, image_arm_directions(points))
    _atomic(folder/"polish-runtime.json", trial)
    path = folder/f"{label}-final.npz" if selected else None
    telemetry = dict(polish=trial, polish_wall_s=perf_counter()-start, input_seed=endpoint["input_seed"],
                     parent_gpu_pose_sha256=_pose_sha(input_q,input_t))
    _atomic(seal,dict(input_file_sha256=source_digest,final_file_sha256=_sha(path) if path else None,
                      telemetry=telemetry))
    return dict(**telemetry, path=path, decision=BoundaryDecision(**trial["boundary"]),anchor=(input_q,input_t))


def _cad_depth(vertices, faces, cad, certificate):
    inside = certificate["inside_body_ids"]
    pairs = sorted({a for a,_ in certificate["surface_pairs"]})
    grid = np.asarray([(i,j,4-i-j) for i in range(5) for j in range(5-i)],float)/4
    depths = []
    if inside:
        depths.extend(cad.nearest(vertices[inside]).distance_m.tolist())
    if pairs:
        coords = np.einsum("ij,fjk->fik",grid,vertices[faces[pairs]]).reshape(-1,3)
        mask = np.abs(igl.winding_number(cad.vertices,cad.faces,coords))>.5
        if mask.any():
            depths.extend(cad.nearest(coords[mask]).distance_m.tolist())
    reverse = certificate["inside_cad_ids"]
    reverse_depth = 0.
    if reverse:
        d2 = igl.point_mesh_squared_distance(cad.vertices[reverse],vertices,faces)[0]
        reverse_depth = 1000.*float(np.sqrt(np.maximum(d2,0.)).max())
    return dict(body_into_cad_mm=1000.*max(depths,default=0.), cad_into_body_mm=reverse_depth,
                measured_on="all frozen contained vertices and 4-segment samples of exact crossing faces")


def _directions(joints, scorer):
    from .pose_priors import body_axes
    from .solver_core import PATCH_LINKS

    side,front,up = (a[0] for a in body_axes(joints[None, ...]))
    hip = joints[2]-joints[1]
    hip_front = np.array([-hip[1],hip[0],0.])
    feature = scorer.direction_features(joints)
    tilt = None
    if np.linalg.norm(hip_front)>1.e-6:
        tilt = float(np.degrees(np.arctan2(up@(hip_front/np.linalg.norm(hip_front)),up[2])))
    arms = {}
    for part in ("left_upper_arm","right_upper_arm","left_forearm","right_forearm"):
        a,b = PATCH_LINKS[part]
        limb = joints[b]-joints[a]
        if np.linalg.norm(limb)>1.e-6:
            dots = np.stack((side,front,up))@(limb/np.linalg.norm(limb))
            angles = np.degrees(np.arccos(np.clip(np.r_[dots,-dots],-1.,1.)))
            arms[part] = dict(bin=feature[part], angles_to_axes_deg=dict(zip(scorer.AXES,angles,strict=True)))
        else:
            arms[part] = dict(bin=feature[part],angles_to_axes_deg=None)
    return dict(scorer_bins=feature, scorer_lean_deg=tilt, arms=arms, macro=macro_check(ACTION,joints)[1])


def _score_endpoint(endpoint, seal, cad, verifier, scorer, readings, model_sha, shadow, positive_time_cap):
    started = perf_counter()
    decision = endpoint["decision"]
    out = {k:v for k,v in endpoint.items() if k not in ("anchor","decision","path")}
    out.update(pose_file=endpoint["path"],boundary=asdict(decision) if decision else None)
    if endpoint["path"] is None:
        return dict(out,status="no_candidate",a_joint=False,b_joint=False,qualified=False)
    path = endpoint["path"]
    if _sha(path) != seal["file_sha256"]:
        raise ValueError(f"Endpoint file changed before scoring: {path}")
    q,t,_ = load_shape_pose(path)
    if _pose_sha(q,t) != seal["pose_sha256"]:
        raise ValueError(f"Endpoint pose changed before scoring: {path}")
    evaluation = evaluate(verifier,q,t,cad,decision.contacts,scorer=scorer,readings=readings,
                          decision=decision,spec=runtime.SPEC,anchor=endpoint["anchor"])
    exact_seconds = perf_counter()-started
    proof = evaluation["strict_certificate"]
    a,b = (evaluation[k] for k in ("track_a","track_b"))
    strict_intent = evaluation["frozen_research"]["intent"]
    diagnostic_start = perf_counter()
    vertices,joints = decode(verifier.body,q,t)
    fold = _measure_fold(verifier,vertices,proof["self_intersection"],model_sha,variant="P9A_post_selection")
    cad_depth = _cad_depth(vertices,verifier.body.faces,cad,proof["cad"])
    directions = _directions(joints,scorer)
    diagnostic_seconds = perf_counter()-diagnostic_start
    clocked = endpoint.get("runtime_wall_s")
    charged = None if clocked is None else clocked+exact_seconds
    in_budget = (None if charged is None and endpoint.get("requires_budget") else
                 charged is None or charged<=positive_time_cap)
    score_data = dict(status="scored", pose_sha256=seal["pose_sha256"],
                      file_sha256=seal["file_sha256"], strict=proof["status"], strict_intent=strict_intent,
                      strict_joint=evaluation["frozen_research"]["joint"],
                      a_physical=a["physical"], b_physical=b["physical"],
                      a_intent=a["intent"]["intent"], b_intent=b["intent"]["intent"],
                      a_joint=a["intent"]["joint"], b_joint=b["intent"]["joint"],
                      qualified=bool(evaluation["frozen_research"]["joint"] and decision.accepted
                                     and in_budget is True),
                      on_budget=in_budget, charged_seconds=charged, cpu_frozen_score_seconds=exact_seconds,
                      cpu_post_score_diagnostic_seconds=diagnostic_seconds,
                      certificate=runtime._metrics(proof), contact_details=proof["contacts"], frozen_lp=proof["support"],
                      direction_angles=directions, intent_clauses={
                          "strict":evaluation["frozen_research"], "a":a["intent"], "b":b["intent"]},
                      cad_depth=cad_depth,
                      self_max_local_depth_mm=fold["max_local_depth_mm"],
                      self_frozen_exact_pairs=fold["frozen_blockers"],
                      self_anatomical_counts=fold["anatomical_counts"],
                      nondeclared_clearance=evaluation["nondeclared_clearance"],
                      evidence=evaluation if shadow else {
                          "strict_certificate":proof, "frozen_research":evaluation["frozen_research"]})
    proxy = endpoint.get("self_proxy")
    score_data["self_proxy_exact_disagreement"] = (
        bool(float(proxy)==0. and fold["frozen_blockers"]>0) if proxy is not None else None)
    if shadow:
        start = perf_counter()
        score_data["p7b_shadow"] = dict(
            planar=_measure_area(verifier.body,vertices,cad,decision.contacts,proof), fold=fold)
        score_data["p7b_shadow_seconds"] = perf_counter()-start
    return dict(out,**score_data)


def _endpoint_seal(endpoints):
    result = {}
    for name,endpoint in endpoints.items():
        p = endpoint["path"]
        if p is None:
            result[name] = None
            continue
        q,t,_ = load_shape_pose(p)
        result[name] = dict(file=str(p),file_sha256=_sha(p),pose_sha256=_pose_sha(q,t))
    return result


def _score_case(out, source, shape, model, cad, assets, protocol_hash, runs, time_cap):
    case = out/"cases"/source/shape
    archived = P8A/source/shape
    prepared = _read(case/"input-receipt.json")
    if _sha(archived/"context.json") != prepared["context_sha256"] or prepared["assets"] != assets:
        raise ValueError("Runtime contact graph, cameras, model or CAD changed.")
    score_receipt = case/"score.json"
    if score_receipt.is_file():
        prior = _read(score_receipt)
        if (prior["protocol_sha256"] != protocol_hash
                or prior["gpu_seals"] != {k:v["sealed_sha256"] for k,v in runs.items()}):
            raise ValueError(f"Existing score uses a different seal: {score_receipt}")
        return prior
    _,ctx,seeds = _load_runtime_context(archived,prepared["p8a_protocol_sha256"])
    scorer,scorer_receipt = _load_scorer()
    body,_,verifier = runtime._body_runtime(model,shape)
    with np.load(case/"input.npz",allow_pickle=False) as data:
        warm_q,warm_t,betas = data["warm_q"],data["warm_t"],data["betas"]
        raw = data["q"],data["t"]
    if _pose_sha(warm_q,warm_t) != prepared["warm"]["pose_sha256"]:
        raise ValueError("P8A fixed seed differs before CPU evaluation.")
    endpoints = {"baseline":_baseline(archived)}
    cpu = case/"cpu"
    cpu.mkdir(exist_ok=True)
    fixed = cpu/"P8A_fixed.npz"
    save_shape_pose(fixed,warm_q,warm_t,betas)
    online = _read(archived/"online-sealed.json")
    name = online["arms"]["new"]["selected"]
    original = _read(archived/"online-candidates"/f"{name}.json")
    endpoints["P8A_fixed"] = dict(path=fixed,decision=BoundaryDecision(**original["decision"]),
                                   anchor=seeds[name],timing_scope="offline counterfactual from archived P8A selected seed")
    timing = {k:_gpu_time(v) for k,v in runs.items()}
    for variant,run in runs.items():
        # Keep the GPU Top-1 immutable. Score every pure endpoint separately for upper bounds.
        selected = run["selected"]
        selected_raw_label = "P9A_raw" if variant==DEFAULT else f"{variant}_raw"
        selected_polish_label = "P9A_P5D_polish" if variant==DEFAULT else f"{variant}_P5D_polish"
        if selected is None:
            for label in (selected_raw_label,selected_polish_label):
                endpoints[label] = dict(path=None,anchor=None,decision=None,variant=variant,
                                        gpu_status="no_eligible_seed",requires_budget=True)
        for seed,row in run["rows"].items():
            label = (f"{variant}_{seed}" if seed!=WARM else "P9A_warm_p8a_fixed")
            if row["status"] == "error":
                missing = dict(path=None,anchor=None,decision=None,variant=variant,input_seed=seed,
                               gpu_status="error",gpu_error=row["error"],seed_seal=row)
                endpoints[label] = missing
                if seed==WARM:
                    endpoints["P9A_warm_P5D_polish"] = missing
                print(source,shape,label,"optimizer_error",flush=True)
                continue
            path = _pose_lock(run["folder"],seed,row)
            metrics = _optimizer_metrics(row)
            gpu_seconds = timing[variant]["primary_charged_s"]
            charged = (prepared["frontend_charged_s"]+gpu_seconds
                       if seed==selected and gpu_seconds is not None else None)
            endpoints[label] = _describe_endpoint(
                path,body,cad,ctx["graph"],raw,input_seed=seed,variant=variant,
                gpu_top1=seed==selected,requires_budget=seed==selected,**metrics)
            if charged is not None:
                charged += endpoints[label]["boundary_elapsed_s"]
            endpoints[label]["runtime_wall_s"] = charged
            if seed==selected and variant==DEFAULT:
                endpoints["P9A_raw"] = endpoints[label]
            if seed==selected or seed==WARM:
                polished_label = ("P9A_P5D_polish" if variant==DEFAULT and seed==selected else
                                  "P9A_warm_P5D_polish" if seed==WARM else f"{variant}_P5D_polish")
                remaining = None if charged is None else time_cap-charged
                polish = _polish(polished_label,endpoints[label],cpu,cad,verifier,ctx,scorer,remaining)
                polish["requires_budget"] = seed==selected
                if charged is not None:
                    polish["runtime_wall_s"] = charged+polish["polish_wall_s"]
                endpoints[polished_label] = polish
                print(source,shape,polished_label,polish["polish"].get("failure"),flush=True)
    seals = _endpoint_seal(endpoints)
    _atomic(cpu/"endpoint-seal.json",dict(protocol_sha256=protocol_hash,
             gpu_seals={k:v["sealed_sha256"] for k,v in runs.items()},endpoints=seals))
    # Only the scoring phase has access to independent readings.
    if source=="set_01":
        kit = Path(_read(P6F/"set_01"/"slice"/"input-lock.json")["kit"])
        intent = kit/"intent.json"
        expected = _read(P6F/"input-registration.json")["slots"]["set_01"]["sealed_intent_sha256"]
    else:
        intent = PROCEDURAL/"score-only"/"intent.json"
        expected = _read(P6C/"run.json")["independent_intent_sha256"]
    if _sha(intent) != expected:
        raise ValueError("Independent intent differs from the archived lock.")
    readings,intent_hash = _read_intent(intent,scorer)
    scores = {}
    for label,endpoint in endpoints.items():
        if label.startswith(f"{DEFAULT}_") and endpoint.get("gpu_top1"):
            # The same file is also P9A_raw. Reuse its independent score after that row.
            continue
        shadow = label in (*MAIN_METHODS,"P9A_warm_p8a_fixed","P9A_warm_P5D_polish") or endpoint.get("gpu_top1")
        row = _score_endpoint(endpoint,seals[label],cad,verifier,scorer,readings,
                              assets["model"]["model_sha256"],shadow,time_cap)
        scores[label] = row
        _atomic(cpu/f"{label}-score.json",row)
        print(source,shape,label,row.get("strict"),row.get("strict_intent"),row.get("qualified"),flush=True)
    if runs[DEFAULT]["selected"] is not None:
        selected_label = f"{DEFAULT}_{runs[DEFAULT]['selected']}"
        scores[selected_label] = scores["P9A_raw"]
        _atomic(cpu/f"{selected_label}-score.json",scores["P9A_raw"])
    archive_score = _read(archived/"online.json")["comparison"]["baseline"]
    baseline = scores["baseline"]
    key_names = ("strict", "a_physical", "b_physical", "a_intent", "b_intent")
    if not all(baseline[k] == archive_score[k] for k in key_names):
        raise ValueError("Frozen baseline score differs from P8A.")
    score = dict(source=source,shape=shape, protocol_sha256=protocol_hash, independent_intent_sha256=intent_hash,
                 scorer=scorer_receipt, gpu_seals={k:v["sealed_sha256"] for k,v in runs.items()},
                 gpu_selection={k:v["selected"] for k,v in runs.items()}, gpu_time=timing,
                 frontend=prepared, endpoint_seal_sha256=_sha(cpu/"endpoint-seal.json"), rows=scores,
                 main={k:scores[k] for k in MAIN_METHODS},
                 pool={v:{s:scores[f"{v}_{s}"] for s in SEEDS} for v in runs},
                 ablations={v:dict(raw=scores[f"{v}_{runs[v]['selected'] or 'raw'}"],polish=scores[f"{v}_P5D_polish"])
                            for v in runs if v!=DEFAULT})
    _atomic(score_receipt,score)
    return score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","score"))
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--source",choices=SOURCES)
    parser.add_argument("--shape",choices=SHAPES)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.parent!=AUDIT.resolve() or not out.name.startswith("p9a-diff-sdf-probe-"):
        parser.error("Use a new P9A local audit output directory.")
    configure_threads()
    model,cad,assets = table_inputs()
    if args.command=="score":
        protocol_hash, panel = _sealed_panel(out, assets["model"]["model_sha256"])
        seconds = _read(out/"protocol.json")["budget"]["full_wall_seconds"]
    for source in (args.source,) if args.source else SOURCES:
        for shape in (args.shape,) if args.shape else SHAPES:
            if args.command=="prepare":
                _prepare(out,source,shape,model,cad,assets)
            else:
                _score_case(out,source,shape,model,cad,assets,protocol_hash,panel[source,shape],seconds)


if __name__=="__main__":
    main()
