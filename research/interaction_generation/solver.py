"""Bounded multi-start contact solving with independent full-mesh acceptance."""
from dataclasses import dataclass, field
from itertools import product
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .sketch import validate_sketch
from .solver_core import LocalModel, PATCH_LINKS, sample_atlas
from .pose_priors import relaxed_arm_pose
from .seat_reanchor import can_reanchor_left_sole, reanchor_left_sole
from .seated_wrist import free_seated_sides, refine_seated_wrists
from .thigh_contact import THIGH_SURFACES, seed_thigh_hands


IMAGE_DIRECTION_WEIGHTS = (1., .35, 0.)
_PALMS = ("left_palm","right_palm")


def direction_attempts(max_starts):
    """Reserve one contact-only start, after the nonzero search budget."""
    if max_starts == 1:
        return (IMAGE_DIRECTION_WEIGHTS[0],)
    nonzero = max_starts-1
    strong = (nonzero+1)//2
    return ((IMAGE_DIRECTION_WEIGHTS[0],)*strong
            + (IMAGE_DIRECTION_WEIGHTS[1],)*(nonzero-strong)
            + (IMAGE_DIRECTION_WEIGHTS[2],))


@dataclass(frozen=True)
class SolverConfig:
    max_starts: int = 8
    max_iterations: int = 28
    max_solutions: int = 1
    fast_acceptance: bool = False
    retreat_image_directions: bool = False
    allow_thigh_touch: bool = False

    def __post_init__(self):
        if not 1 <= self.max_starts <= 8 or not 1 <= self.max_iterations or not 1 <= self.max_solutions <= 2:
            raise ValueError("Expected 1–8 starts, positive iterations and 1–2 solutions.")


@dataclass
class Candidate:
    q: np.ndarray
    t: np.ndarray
    report: dict
    start: str
    cost: float
    features: dict = field(default_factory=dict)


@dataclass(frozen=True)
class JointRefinement:
    """Opt-in accelerated P4 backend for one declared explicit start."""

    seconds: float
    observations: tuple = ()
    compensation_joints: tuple = ()

    def __post_init__(self):
        if not np.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("Joint refinement needs a positive finite search budget.")


def _solve_joint_start(body, verifier, cad, view_axes, config, starting_pose, contacts, options):
    from .p4_joint_search import run_joint

    started = perf_counter()
    q, t = starting_pose
    ledger = _ledger()
    model = LocalModel(body, cad, sample_atlas(body), list(contacts), list(options.observations),
                       view_axes, q, t, ledger, thigh_atlas=verifier.thigh_atlas)
    states, search = run_joint(model, verifier, q, t, max_iterations=config.max_iterations,
                               deadline=started+options.seconds,
                               compensation_joints=options.compensation_joints, optimized=True)
    seconds = perf_counter()-started
    q, t = states[-1]
    report = verifier.evaluate(q, t, cad, contacts)
    passed = report["status"] == "pass"
    candidate = Candidate(q, t, report, "provided/0", 0.)
    return dict(status="pass" if passed else "budget_exhausted",
                solutions=[candidate] if passed else [], diagnostic=None if passed else candidate,
                logs=[], excluded=[], starts_used=1, timing=dict(elapsed_s=perf_counter()-started,
                search_s=seconds), joint_search=dict(search, accepted_steps=len(states)-1))


def resolve_observation(rows, semantic_regions, available, *, allow_thigh_touch=False):
    """Resolve semantic region candidates and side ambiguity without metric observations."""
    branches = []
    for row in rows:
        if row["role"] == "unknown":
            continue
        targets = ("left_thigh","right_thigh") if allow_thigh_touch and row["role"]=="touch" else ()
        generic = {"thigh":targets} if allow_thigh_touch else {}
        names = list(dict.fromkeys(
            target for cue in row["surface_candidates"] for target in semantic_regions.get(cue,generic.get(cue,[cue]))
            if target == "ground" or target in targets
            or (target in available and (not allow_thigh_touch or target not in THIGH_SURFACES))))
        parts = row["body_parts"]
        pairs = [(part,name,row["role"]) for part,name in product(parts,names)
                 if name not in targets or part in _PALMS]
        if not pairs:
            if row["visibility"] != "visible":
                continue
            return [],[f"unbound_finite_surface:{','.join(row['surface_candidates'])}"]
        if row["visibility"] != "ambiguous" and len(parts)>1 and len(names)==1:
            branches.append([pairs])
        else:
            branches.append([[pair] for pair in pairs])
    if not branches:
        return [],["no_resolved_constraints"]
    options = []
    for selection in product(*branches):
        option = list(dict.fromkeys(c for group in selection for c in group))
        if any(role in {"touch","support"} for _,_,role in option):
            options.append(option)
        if len(options)==8:
            break
    return options,([] if options else ["no_resolved_positive_contact"])


def geometric_distinct(q1,t1,q2,t2):
    ids = [0,1,2,4,5,6,16,17,18,19,20,21]
    rotations = Rotation.from_rotvec(q1[ids]).inv()*Rotation.from_rotvec(q2[ids])
    degrees = np.rad2deg(rotations.magnitude())
    native_horizontal_m = np.linalg.norm((t1-t2)[[0,2]])
    return bool(degrees[0] >= 21 or np.count_nonzero(degrees[1:] >= 22) >= 2 or
                (native_horizontal_m >= .14 and np.count_nonzero(degrees[1:] >= 12) >= 2))


def _ledger():
    timing = ("analytic_ik_s","sparse_skin_s","bvh_s","self_proxy_s","gauss_newton_s","normal_equations_s",
              "full_decode_s","full_cad_s","full_self_s","full_support_s","elapsed_s","wrist_refine_s")
    counts = ("bvh_points","sparse_batches","sparse_evaluations","self_proxy_evaluations","iterations",
              "trial_steps","accepted_steps","backtracks","rollbacks","full_checks","full_checks_in_inner_loop",
              "self_scan_skipped","wrist_full_checks")
    return {**dict.fromkeys(timing,0.),**dict.fromkeys(counts,0)}


def _norm(r):
    return float(r@r)


def _refine(local,config):
    trace = []
    x = np.zeros(local.dim)
    started = perf_counter()
    damping = .006
    eps = .00015
    trust = np.r_[np.full(local.lower_count,.15),np.full(3,.025)]
    bound = np.r_[np.full(local.lower_count,.82),np.full(3,.19)]
    if local.incumbent:
        bound *= .55
    else:
        bound[:local.lower_count][local.free_rotations] = .09
    if local.polish:
        bound = np.minimum(bound,np.r_[np.full(local.lower_count,.18),np.full(3,.025)])
    stagnant = 0
    decoded = local.decode(x[None,:])
    state = local.correspondence(decoded[2][0])
    r = local.residual(x[None,:],state,decoded)[0]
    score = _norm(r)
    initial_cost = score
    for index in range(config.max_iterations):
        local.ledger["iterations"] += 1
        probes = np.vstack((x,x+np.eye(local.dim)*eps))
        residuals = local.residual(probes,state)
        linear_started = perf_counter()
        jacobian = (residuals[1:]-residuals[0]).T/eps
        gradient = jacobian.T@r
        matrix = jacobian.T@jacobian
        delta = np.linalg.solve(matrix+damping*np.eye(local.dim),-gradient)
        local.ledger["normal_equations_s"] += perf_counter()-linear_started
        step = delta*min(1.0,1.0/max(1e-10,float(np.max(np.abs(delta)/trust))))
        if np.linalg.norm(step) < 2e-5:
            trace.append(dict(iteration=index,cost=score,terminal="small_step"))
            break
        accepted = False
        for scale in (1.,.5,.25,.125):
            local.ledger["trial_steps"] += 1
            trial = np.clip(x+step*scale,-bound,bound)
            trial_decode = local.decode(trial[None,:])
            trial_state = local.correspondence(trial_decode[2][0])
            trial_r = local.residual(trial[None,:],trial_state,trial_decode)[0]
            trial_score = _norm(trial_r)
            if np.isfinite(trial_score) and trial_score < score - 1e-9:
                decrease = score-trial_score
                x,r,score,state,decoded = trial,trial_r,trial_score,trial_state,trial_decode
                damping = max(damping*.70,.00005)
                stagnant = stagnant+1 if decrease<2e-7 else 0
                local.ledger["accepted_steps"] += 1
                trace.append(dict(iteration=index,cost=score,step_scale=scale,damping=damping))
                accepted = True
                break
            local.ledger["backtracks"] += 1
        if not accepted:
            damping *= 4.
            stagnant += 1
            trace.append(dict(iteration=index,cost=score,step_scale=0.,damping=damping))
        if stagnant >= 3:
            break
    local.ledger["gauss_newton_s"] += perf_counter()-started
    q,t = decoded[0][0],decoded[1][0]
    return q.astype(np.float32),t.astype(np.float32),score,initial_cost,trace


def _exact(verifier,cad,contacts,q,t,ledger,*,repair_witnesses=None):
    ledger["full_checks"] += 1
    report = (verifier.evaluate(q,t,cad,contacts) if repair_witnesses is None else
              verifier.evaluate(q,t,cad,contacts,repair_witnesses=repair_witnesses))
    ledger["self_scan_skipped"] += report["self_intersection"]["status"]=="not_checked"
    for measured,label in {"decode_s":"full_decode_s","cad_s":"full_cad_s",
                           "self_cross_s":"full_self_s","contact_support_s":"full_support_s"}.items():
        ledger[label] += report["timing_s"][measured]
    return report


def _exact_reason(report):
    outcome = []
    if report["cad"]["status"] != "pass":
        outcome.append("original_cad_interference")
    if report["self_intersection"]["new_pair_count"]:
        outcome.append("new_body_self_intersection")
    if report["ground_min_mm"] < -.0001:
        outcome.append("ground_penetration")
    outcome.extend("missing_contact:"+c["body_part"] for c in report["contacts"] if c["status"] != "pass")
    if report["support"]["status"] != "pass":
        outcome.append("support_equilibrium")
    outcome.extend(report["naturalness"]["violations"])
    return outcome


def _cad_witness_vertices(body,report,limit=118):
    receipt = report["cad"]
    index = np.array([pair[0] for pair in receipt["surface_pairs"]],dtype=int)
    owned = np.unique(np.r_[receipt["inside_body_ids"],body.faces[index].ravel()]).astype(int)
    if len(owned)>limit:
        owned = owned[np.linspace(0,len(owned)-1,limit).astype(int)]
    return owned


def _free_limb_seed(q,contacts,variant,hand_mean=None):
    """Use the same comfortable rest family for any unsupported arm."""
    q = q.copy()
    constrained = {c["body_part"].split("_")[0] for c in contacts
                   if c["role"] in {"touch","support"} and c["body_part"].endswith(("_palm","_elbow"))}
    seated = any(c["body_part"]=="pelvis" for c in contacts)
    elevated_support = sum(c["body_part"].endswith("_sole") and c["surface"]!="ground"
                           and c["role"]=="support" for c in contacts)==2
    for i,side in enumerate(("left","right")):
        if side not in constrained:
            relaxed_arm_pose(q,i,variant,hand_mean,seated,elevated_support)
    q[22,0] = np.deg2rad((2,2,3,1,0,4,2,1)[variant%8])
    if variant:
        # Small anatomically coupled foot variations preserve a flat initial sole aim.
        # They change both the ankle/forefoot skin deformation and the open-stance options.
        angle = np.deg2rad((0,5,-5,3,-3,7,-7,2)[variant%8])
        q[[7,8],0] += [angle,-angle*.75]
        q[[10,11],0] -= [angle,-angle*.75]
    return q


def solve(body,verifier,cad,sketch,semantic_regions,view_axes,*,config=SolverConfig(),
          starting_pose=None,known_contacts=None,certified_initial=None,extra_accept=None,
          view_camera=None,view_cameras=None,joint_refinement=None):
    """Solve from observations or refine one supplied initial pose.

    The exact verifier is only used for a starting-pose baseline and converged
    candidates. Weak-sketch paths never receive a witness pose.
    """
    if joint_refinement is not None:
        if (starting_pose is None or not known_contacts or config.max_starts != 1 or
                config.max_solutions != 1 or config.retreat_image_directions or config.fast_acceptance or
                any(x is not None for x in (certified_initial, extra_accept, view_camera, view_cameras))):
            raise ValueError("Joint refinement requires one explicit start and a fixed contact graph.")
        axes = np.asarray(view_axes, dtype=float)
        if axes.shape != (2, 3) or not np.allclose(axes@axes.T, np.eye(2), atol=1.e-6):
            raise ValueError("Expected two orthonormal image-space furniture axes.")
        return _solve_joint_start(body, verifier, cad, axes, config, starting_pose,
                                  known_contacts, joint_refinement)
    started = perf_counter()
    ledger = _ledger()
    atlas = sample_atlas(body)
    diagnostics, excluded, solutions = [], [], []
    best_failure = None
    best_failure_rank = None
    failure_contacts = None
    incumbent = None
    seed_list = []
    exposed = np.empty(0,dtype=int)
    warm = {}
    floor_restarts = {}
    floor_tried = set()
    native_count = {}
    warm_used = 0
    retreat = config.retreat_image_directions and starting_pose is None
    pinhole = None
    thigh_atlas = verifier.thigh_atlas if config.allow_thigh_touch else None
    if config.allow_thigh_touch and thigh_atlas is None:
        raise ValueError("Attached thigh touch requires an opt-in independent verifier.")
    view_axes = np.asarray(view_axes,dtype=float)
    if view_axes.shape != (2,3) or not np.allclose(view_axes@view_axes.T,np.eye(2),atol=1e-6):
        raise ValueError("Expected two orthonormal image-space furniture axes.")
    if starting_pose is not None:
        if not known_contacts:
            raise ValueError("Explicit refinement requires the declared contact constraints.")
        q,t = starting_pose
        if certified_initial is None:
            certified_initial = _exact(verifier,cad,known_contacts,q,t,ledger)
        if certified_initial["status"] == "pass":
            incumbent = Candidate(q.copy(),t.copy(),certified_initial,"verified_initial",np.inf)
        count = config.max_starts if incumbent is None else 1
        seed_list.append(("provided",known_contacts,[],[(q,t)]*count))
    else:
        from .seeds import initial_poses
        from .hand_seed import dress_hands
        sketch = validate_sketch(sketch)
        if sketch["record_kind"] != "image_observation":
            raise ValueError("Expected observations at the single-image weak sketch level.")
        view_ids = [view["view_id"] for view in sketch["views"]]
        if retreat:
            from .image_directions import register_pinhole_views
            pinhole = register_pinhole_views(view_ids,view_axes,view_camera=view_camera,view_cameras=view_cameras)
        elif len(view_ids)>1 and any(h.get("pose_observations") for h in sketch["hypotheses"]):
            raise ValueError("Multi-view directions require the registered per-view pinhole mode.")
        started_ik = perf_counter()
        for h in sketch["hypotheses"]:
            options,reasons = resolve_observation(h["contacts"],semantic_regions,set(cad.regions),
                                                  allow_thigh_touch=config.allow_thigh_touch)
            excluded.extend({"hypothesis":h["id"],"reason":r} for r in reasons)
            obs = h.get("pose_observations",[])
            if retreat:
                obs = [item for item in obs if item["segment"] in PATCH_LINKS and item.get("confidence",1.)>0.]
            for i,option in enumerate(options):
                contacts = [dict(body_part=part,surface=surface,role=role,samples=atlas[part].tolist())
                            for part,surface,role in option]
                seed_observations = [] if retreat else obs
                furniture = ([edge for edge in contacts if edge["surface"] not in THIGH_SURFACES]
                             if thigh_atlas is not None else contacts)
                if len(furniture)!=len(contacts) and not any(edge["role"]=="support" for edge in furniture):
                    excluded.append(dict(hypothesis=h["id"],reason="no_external_support"))
                    continue
                seats_with_thigh_touch = len(furniture)!=len(contacts) and any(
                    edge["body_part"]=="pelvis" and edge["surface"]!="ground" and edge["role"]=="support"
                    for edge in furniture)
                seeds = initial_poses(body,cad,furniture,seed_observations,max_starts=config.max_starts,
                                      seat_clearance=seats_with_thigh_touch)
                if not seeds:
                    excluded.append(dict(hypothesis=h["id"],reason="no_supported_initialization"))
                    continue
                seed_list.append((f"{h['id']}:{i}",contacts,obs,seeds))
        ledger["analytic_ik_s"] += perf_counter()-started_ik

    has_directions = retreat and any(obs for _,_,obs,_ in seed_list)
    schedule = direction_attempts(config.max_starts) if has_directions else (0.,)*config.max_starts
    starts_used = 0
    for _ in range(config.max_starts):
        for name,contacts,obs,seeds in seed_list:
            if starts_used >= config.max_starts or len(solutions)>=config.max_solutions:
                break
            variant = native_count.get(name,0)
            weight = schedule[starts_used] if retreat else None
            if weight and not obs:
                continue
            use_warm = name in warm and warm_used<3
            has_floor_retry = name in floor_restarts
            zero_restart = has_directions and weight == 0.
            if zero_restart:
                # Restart from contact evidence before admitting any contact-only output.
                if name != seed_list[0][0]:
                    continue
                variant = 0
                use_warm = has_floor_retry = False
                exposed = np.empty(0,dtype=int)
            if variant >= len(seeds) and not use_warm and not has_floor_retry:
                continue
            starts_used += 1
            ident = f"{name}/{starts_used-1}"
            floor_retry = floor_restarts.pop(name,None) if has_floor_retry else None
            previous = warm.pop(name) if use_warm and floor_retry is None else None
            if floor_retry is not None:
                q,t,score,shift = floor_retry
                triangular,depth = [],0
            elif previous is not None:
                warm_used += 1
                q,t,prior_report,depth,triangular = previous
                if len(triangular)>32:
                    triangular = [triangular[i] for i in np.linspace(0,len(triangular)-1,32).astype(int)]
                exposed = _cad_witness_vertices(body,prior_report)
            else:
                q,t = seeds[variant]
                native_count[name] = variant+1
                triangular,depth = [],0
            if starting_pose is None and previous is None and floor_retry is None:
                tick = perf_counter()
                furniture = ([edge for edge in contacts if edge["surface"] not in THIGH_SURFACES]
                             if thigh_atlas is not None else contacts)
                hand_observations = {"pose_observations":[] if retreat else obs,"view_axes":view_axes}
                q = dress_hands(body,cad,furniture,hand_observations,q,t,variant=variant)
                q = _free_limb_seed(q,contacts,variant,body.hand_mean.numpy())
                if len(furniture)!=len(contacts):
                    q = seed_thigh_hands(body,thigh_atlas,q,t,contacts,observations=hand_observations,variant=variant)
                terrain_turn = sum(c["body_part"].endswith("_sole") and c["surface"]!="ground"
                                   for c in contacts)==2 and variant>0
                answer_turn = solutions and config.max_solutions>1 and not any(
                    c["body_part"].endswith("_palm") for c in contacts)
                if terrain_turn or answer_turn:
                    turn = Rotation.from_rotvec([0.,np.deg2rad(25 if variant%2 else -25),0.])
                    q[0] = (turn*Rotation.from_rotvec(q[0])).as_rotvec()
                ledger["analytic_ik_s"] += perf_counter()-tick
            if floor_retry is None:
                active_atlas = {**atlas,"collision":np.unique(np.r_[atlas["collision"],exposed])}
                soft_observations = [] if weight == 0. else obs
                local = LocalModel(body,cad,active_atlas,contacts,soft_observations,view_axes,q,t,ledger,incumbent is not None,
                                   translation_only=starting_pose is not None and incumbent is None,
                                   polish=previous is not None,triangle_pairs=triangular,direction_weight=weight,
                                   pinhole=pinhole,thigh_atlas=thigh_atlas)
                check_counter = ledger["full_checks"]
                rq,rt,score,initial_cost,steps = _refine(local,config)
                ledger["full_checks_in_inner_loop"] += ledger["full_checks"]-check_counter
                standing_palms = local.palms_standing
                start_mode = "sparse_restart" if previous is not None else "analytic"
            else:
                rq,rt,initial_cost,steps = q,t,score,[{"seated_sole_forward_m":shift}]
                standing_palms = False
                start_mode = "analytical_floor_reanchor"
            recovery_budget = starts_used<config.max_starts and warm_used<3 and depth<3
            report = _exact(verifier,cad,contacts,rq,rt,ledger,
                            repair_witnesses=recovery_budget if config.fast_acceptance else None)
            passed = report["status"] == "pass"
            features = {}
            if passed and extra_accept is not None:
                passed,features = extra_accept(rq,rt,report)
            distinct = all(geometric_distinct(rq,rt,s.q,s.t) for s in solutions)
            if passed and distinct and starting_pose is None and free_seated_sides(contacts,cad.regions):
                tick = perf_counter()
                trial,trial_report,wrist,checks = refine_seated_wrists(body,verifier,cad,rq,rt,contacts,report)
                ledger["wrist_full_checks"] += checks
                if wrist is not None:
                    if wrist["adopted"]:
                        admissible,trial_features = extra_accept(trial,rt,trial_report) if extra_accept else (True,{})
                        if admissible and all(geometric_distinct(trial,rt,s.q,s.t) for s in solutions):
                            rq,report,features = trial,trial_report,trial_features
                        else:
                            wrist = dict(adopted=False,before=wrist["before"],after=wrist["before"])
                    features["seated_free_wrist"] = wrist
                ledger["wrist_refine_s"] += perf_counter()-tick
            self_report = report["self_intersection"]
            if retreat:
                features.update(direction_used="nonzero" if weight else "zero_fallback",direction_weight=weight)
            candidate = Candidate(rq,rt,report,ident,score,features)
            diagnostics.append(dict(id=ident,status="accepted" if passed and distinct else
                                    "duplicate" if passed else "exact_rejected",
                                    initial_cost=initial_cost,final_cost=score,trajectory=steps,
                                    reasons=_exact_reason(report)+features.get("failed",[]),checks=report["checks"],
                                    final_cad_faces=report["cad"]["surface_pair_count"],
                                    self_scan_status=report["self_intersection"]["status"],
                                    final_self_pairs=report["self_intersection"]["new_pair_count"],
                                    final_joint_fold_pairs=report["self_intersection"]["adjacent_joint_fold_count"],
                                    final_intrinsic_toe_pairs=report["self_intersection"]["intrinsic_toe_pair_count"],
                                    final_cross_label_pairs=report["self_intersection"]["cross_label_blocking_count"],
                                    final_same_label_blocking_pairs=report["self_intersection"]["same_label_blocking_count"],
                                    previous_cad_witness_samples=len(exposed),sparse_self_witness_pairs=len(triangular),
                                    start_mode=start_mode,
                                    **(dict(direction_weight=weight,direction_count=len(obs) if weight else 0,
                                            direction_projection="pinhole") if retreat else {})))
            exposed = _cad_witness_vertices(body,report)
            if passed and distinct:
                solutions.append(candidate)
            elif not passed:
                # Scores across different direction strengths have different objectives.
                rank = (weight or 0.,score)
                if best_failure_rank is None or rank < best_failure_rank:
                    best_failure,best_failure_rank,failure_contacts = candidate,rank,contacts
            skin_witnesses = self_report["new_pairs"]
            if standing_palms:
                skin_witnesses = sorted(skin_witnesses+self_report["adjacent_joint_fold_pairs"])
            restart_limit = 3 if standing_palms or len(skin_witnesses)<=4 else 1
            if (not passed and starting_pose is None and starts_used<config.max_starts and
                    name not in floor_tried and can_reanchor_left_sole(report,contacts)):
                floor_tried.add(name)
                tick = perf_counter()
                moved = reanchor_left_sole(body,rq,rt,cad,contacts,report)
                ledger["analytic_ik_s"] += perf_counter()-tick
                if moved is not None:
                    floor_restarts[name] = (moved[0],rt,score,moved[1])
            if (not passed and self_report["status"]!="not_checked" and depth<restart_limit and
                    report["checks"]["contacts"]=="pass" and report["checks"]["naturalness"]=="pass" and
                    len(skin_witnesses)<=170 and
                    (report["cad"]["surface_pair_count"]<=32 or
                     not skin_witnesses) and
                    (skin_witnesses or len(exposed))):
                union = list(dict.fromkeys(tuple(item) for item in skin_witnesses+triangular))
                warm[name] = (rq,rt,report,depth+1,[list(item) for item in union])
            elif (not passed and depth==0 and thigh_atlas is not None
                    and any(edge["surface"] in THIGH_SURFACES for edge in contacts)
                    and 0 < report["cad"]["surface_pair_count"] <= 32 and len(exposed)
                    and report["checks"]["naturalness"]=="pass"
                    and all(row["min_distance_mm"]<=10 for row in report["contacts"] if row["status"]=="fail")):
                # Recover a nearly seated pose from actual CAD witnesses even if
                # a support patch is missing its final few close vertices.
                warm[name] = (rq,rt,report,1,[])
    if not solutions and incumbent is not None:
        solutions.append(incumbent)
        ledger["rollbacks"] += 1
    if best_failure is not None and best_failure.report["self_intersection"]["status"]=="not_checked":
        tick = perf_counter()
        best_failure.report = verifier.evaluate(best_failure.q,best_failure.t,cad,failure_contacts)
        ledger["diagnostic_recheck_s"] = perf_counter()-tick
    else:
        ledger["diagnostic_recheck_s"] = 0.
    status = "pass" if solutions else "budget_exhausted" if starts_used else "condition_excluded"
    ledger["elapsed_s"] = perf_counter()-started
    result = dict(status=status,solutions=solutions,diagnostic=best_failure,logs=diagnostics,
                  excluded=excluded,starts_used=starts_used,timing=ledger)
    if retreat:
        result.update(direction_used=solutions[0].features["direction_used"] if solutions else None,
                      direction_observations_available=bool(has_directions))
    return result
