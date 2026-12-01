"""Opt-in P4 Gauss–Newton search against a fixed local geometric model."""

import copy
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .acceptance import SMPLX_MOUTH_BOUNDARY_EDGES
from .geometry import SURFACE_EPS_M, check_meshes
from .p4_escape import bearing_lift, cad_violation, passes_transition, self_violation
from .p4_nearfield import ChordRig, FaceNeighborhood, SCOPES, fixed_decrease, interval_safe, skin_chord_error
from .p4_pose_anchor import FreeArmAnchor, free_arm_sides
from .p4_support import start_support
from .solver_core import SparseSkin


def fixed_rows(model, x, y, state):
    # LocalModel ranks contact samples from the first row. Batching is essential
    # even when both evaluations already share their nearest points and normals.
    return model.residual(np.stack((x, y)), state)


def stage_variables(rotation_ids, stage, contacts):
    bearing = any(c["role"] == "support" and c["body_part"].endswith("_palm") for c in contacts)
    arm = rotation_ids[:, 0] >= 13
    if stage == "A":
        enabled = rotation_ids if bearing else rotation_ids[~arm]
        return enabled, np.full(len(enabled), .82), .19
    enabled = rotation_ids[arm | np.isin(rotation_ids[:, 0], [1, 2, 3, 4, 5, 6, 7, 8, 9])]
    limit = np.where(enabled[:, 0] >= 13, .82, np.deg2rad(3.))
    return enabled, limit, .008


def _full(body, q, t):
    with torch.inference_mode():
        v, j = body(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32))
    return v.numpy(), j.numpy()


def _joint_rows(model, x, nearfield, *, decoded=None, cranial=None):
    state, skin, witnesses, anchor, free_sides = nearfield
    decoded = model.decode(x) if decoded is None else decoded
    base = model.residual(x, state, decoded)
    rows = [base]
    if free_sides:
        rows.append(anchor.residual(decoded[3], free_sides))
    if skin is not None:
        vertices, _ = skin.evaluate(decoded[0], decoded[1])
        rows.append(witnesses.residual(vertices))
    if cranial is not None:
        from .p5f_search import head_proxy_rows

        rows.append(head_proxy_rows(decoded[3],cranial))
    return np.column_stack(rows), base


def _linearize(model, x, neighborhood, body, vertices, log, anchor, free_sides, *, witness_selector=None):
    begun = perf_counter()
    decoded = model.decode(x[None, :])
    witnesses = (neighborhood.witnesses(vertices) if witness_selector is None else
                 witness_selector(neighborhood,vertices))
    if len(witnesses.pairs):
        ids, inverse = np.unique(witnesses.support, return_inverse=True)
        skin = SparseSkin(body, ids)
        witnesses = type(witnesses)(witnesses.pairs, inverse.reshape(witnesses.support.shape), witnesses.axes)
    else:
        skin = None
    log["nearfield_s"] += perf_counter()-begun
    return model.correspondence(decoded[2][0]), skin, witnesses, anchor, free_sides


def _path_ok(neighborhood, rig, body, current, trial, active_regions, *, optimized=False):
    q, t, start = current
    u, s, end = trial
    feature = Rotation.from_rotvec(q[1:].astype(float)).as_matrix()-np.eye(3)
    offset = rig.corrective @ np.linalg.norm(feature.reshape(54, 9), axis=1)
    error = skin_chord_error(rig, u.astype(float)-q, offset) + 2e-6
    pairs = (neighborhood.path_pairs(start, end, error, active_regions) if optimized
             else neighborhood.pairs(start, end, error=error))
    if not len(pairs):
        return True, 0, 0
    start_hits = neighborhood.crossings(start, pairs)
    end_hits = neighborhood.crossings(end, pairs)
    def protected(pair):
        return tuple(sorted(neighborhood.labels[list(pair)])) not in active_regions

    excess = any(protected(pair) for pair in end_hits.keys()-start_hits.keys())
    worse = any(protected(pair) and depth > start_hits[pair]+SURFACE_EPS_M
                for pair, depth in end_hits.items() if pair in start_hits)
    if excess or worse:
        return False, len(start_hits), len(end_hits)
    fresh = np.array([p for p in pairs if tuple(p) not in start_hits and protected(p)],
                     dtype=int).reshape(-1, 2)
    frames = {0.: start, 1.: end}

    def frame(weight):
        if weight not in frames:
            frames[weight], _ = _full(body, (1-weight)*q+weight*u, (1-weight)*t+weight*s)
        return frames[weight]

    return interval_safe(neighborhood, frame, error, 0., 1., fresh), len(start_hits), len(end_hits)


def _crossing_receipt(verifier, vertices, q, t, contacts, *, exhaustive=True):
    thighs = [verifier.thigh_atlas.measure_contact(vertices, edge) for edge in contacts
              if verifier.thigh_atlas is not None and edge["surface"] in ("left_thigh", "right_thigh")]
    return verifier._self_intersection(vertices, q, t, exhaustive=exhaustive, thigh_rows=thighs)


def _colliding_labels(cad_report, active_regions, face_labels, vertex_labels):
    labels = {part for region in active_regions for part in region}
    labels.update(face_labels[body_face] for body_face, _ in cad_report["surface_pairs"])
    labels.update(vertex_labels[cad_report["inside_body_ids"]])
    return labels


def settled(report):
    """Stop on a full original certificate. The locked intent scorer is not consulted."""
    return (report["status"] == "pass"
            and all(report["checks"][key] == "pass" for key in ("geometry", "contacts", "support", "naturalness"))
            and report["cad"]["status"] == "pass"
            and report["self_intersection"]["status"] == "pass")


def run_joint(local, verifier, q, t, *, enabled_support=True, max_iterations=28, deadline=None,
              initial_certificate=None, compensation_joints=(), optimized=False, research=None):
    """Return accepted poses and trial receipts. Caller supplies independent final certificates."""
    log = dict(nearfield_s=0., nearfield_backtracks=0, support_s=0., support_checks=0,
               support_rejected=0, fixed_rejected=0, cad_s=0., events=[], timed_out=False, started_iterations=0)
    body, cad = verifier.body, local.cad
    q, t = np.array(q, dtype=np.float32), np.array(t, dtype=np.float32)
    vertices, joints = _full(body, q, t)
    report = initial_certificate if initial_certificate is not None else verifier.evaluate(q, t, cad, local.contact)
    accepted = [(q, t)]
    support_options = {}
    if optimized:
        from .p5d_exact_search import measure_fast, static_search, trial_self_pairs
        support_options['measure_margin'] = measure_fast
    support = start_support(vertices, joints, cad, local.contact, log, **support_options) if enabled_support else None
    if settled(report):
        log["steady_stop"] = "input"
        return accepted, log
    net_escape = research is not None and research.p5f_net_escape_gate
    if net_escape:
        from .p5f_search import cad_regions, contact_debt, contacts_preserved, escape_progress, next_damping

        debt = contact_debt(vertices,cad,local.contact)
        articulated_contact = any(c['surface'] in ('left_thigh','right_thigh') for c in local.contact)
        exact_contact = [r['status'] for r in report['contacts']] if articulated_contact else None
    initial_self = report["self_intersection"]
    exclusions = verifier.baseline_pairs | verifier.intrinsic_patch_pairs
    for key in ("adjacent_joint_fold_pairs", "intrinsic_toe_pairs", "thigh_touch_pairs", "eyeball_shell_pairs"):
        exclusions = exclusions | set(map(tuple, initial_self.get(key, ())))
    scopes = SCOPES | {tuple(labels) for labels in initial_self["new_label_pairs"]}
    shape_proxy = research is not None and research.p5f_shape_scaled_proxy
    cranial = None
    if shape_proxy:
        from .p5f_search import HEAD_SCOPES, shape_proxies, stage_free_axes

        scopes = scopes | HEAD_SCOPES
        caps, cranial = shape_proxies(body,local.cap)
        log["research_capsule_mm"] = (1000*caps[:,2]).tolist()
        log["research_head_jaw_mm"] = (1000*cranial[:2]).tolist()
    if optimized:
        neighborhood, rig = static_search(body, _full, scopes, exclusions, verifier.face_labels)
    else:
        rest, _ = _full(body, np.zeros_like(q), np.zeros_like(t))
        neighborhood = FaceNeighborhood(body.faces, verifier.face_labels, scopes, excluded=exclusions, rest=rest)
        rig = ChordRig(body)
    faces = body.faces
    cad_prior = cad_violation(vertices, faces, cad, report["cad"])
    self_prior = self_violation(vertices, faces, initial_self["new_pairs"])
    active_regions = {tuple(row) for row in initial_self["new_label_pairs"]}
    anchor = FreeArmAnchor.from_seed(joints)
    vertex_labels = body.weights.numpy().argmax(axis=1)
    current_cad_report = report["cad"]
    a_budget = (2*max_iterations+2)//3
    stage_arm_axes = ()
    if research is not None and research.p5f_stage_a_arms:
        from .p5f_search import arm_escape_axes, stage_a_budget

        stage_arm_axes = arm_escape_axes(local.rotation_ids,active_regions)
        a_budget = stage_a_budget(max_iterations,stage_arm_axes)
    witness_selector = None
    if research is not None and research.p5f_witness_cap:
        from .p5f_search import stratified_witnesses

        def witness_selector(index, mesh):
            return stratified_witnesses(index,mesh,active_regions,log)
    for stage, budget in (("A", a_budget), ("B", max_iterations-a_budget)):
        model = copy.copy(local)
        if shape_proxy:
            model.cap = caps
        model.q, model.t = q.astype(float), t.astype(float)
        if stage == "A":
            bearing = [(edge, ids) for edge, ids in zip(local.contact, local.layout, strict=True)
                       if edge["role"] == "support"]
            model.contact = [edge for edge, _ in bearing]
            model.layout = [ids for _, ids in bearing]
        model.rotation_ids, rot_limits, translation_limit = stage_variables(local.rotation_ids, stage, local.contact)
        if len(stage_arm_axes) and stage == "A":
            existing = {tuple(axis) for axis in model.rotation_ids}
            opened = np.array([axis for axis in stage_arm_axes if tuple(axis) not in existing],dtype=int).reshape(-1,2)
            model.rotation_ids = np.concatenate((model.rotation_ids,opened))
            rot_limits = np.r_[rot_limits,np.full(len(opened),np.deg2rad(15.))]
        elif len(stage_arm_axes) and stage == "B":
            rot_limits = np.maximum(rot_limits,np.deg2rad(6.))
            translation_limit = .015
        if stage == "B" and compensation_joints:
            compensation = np.isin(model.rotation_ids[:, 0], compensation_joints)
            rot_limits[compensation] = np.deg2rad(10.)
            translation_limit = .030
        if shape_proxy:
            witnessed = {label for pair in active_regions for label in pair}
            head_axes = [(joint,axis) for joint in sorted(witnessed & {15,22}) for axis in (0,1)]
            if head_axes:
                model.rotation_ids = np.concatenate((model.rotation_ids,np.array(head_axes)))
                rot_limits = np.r_[rot_limits,np.full(len(head_axes),np.deg2rad(4.))]
        model.lower_count = len(model.rotation_ids)
        model.free_rotations = (stage_free_axes(local.rotation_ids,local.free_rotations,model.rotation_ids)
            if shape_proxy else local.free_rotations[np.isin(local.rotation_ids[:, 0], model.rotation_ids[:, 0])])
        model.dim = model.lower_count+3
        if stage == "A":
            # Retain the old free-arm prior on the already open axes.
            free = model.free_rotations & (rot_limits > .27) if len(stage_arm_axes) else model.free_rotations
            rot_limits[free] = .09
        bound = np.r_[rot_limits, np.full(3, translation_limit)]
        trust = np.minimum(bound, np.r_[np.full(model.lower_count, .15), np.full(3, .025)])
        fd = .00015
        unit = np.eye(model.dim)
        x = np.zeros(model.dim)
        damping, misses = .006, 0
        linear = probes = None
        for iteration in range(budget):
            if deadline is not None and perf_counter() >= deadline:
                log["timed_out"] = True
                return accepted, log
            log["started_iterations"] += 1
            recovering = net_escape and (cad_prior.blocked or self_prior.blocked or any(debt))
            if not optimized or linear is None:
                free_sides = free_arm_sides(local.contact, _colliding_labels(
                    current_cad_report, active_regions, verifier.face_labels, vertex_labels))
                linear = _linearize(model, x, neighborhood, body, vertices, log, anchor, free_sides,
                                    witness_selector=witness_selector)
                probes, _ = _joint_rows(model, np.vstack((x, x+unit*fd)), linear,cranial=cranial)
            r, jac = probes[0], (probes[1:]-probes[0]).T/fd
            delta = np.linalg.solve(jac.T@jac+damping*unit, -jac.T@r)
            step = delta/max(1., float(np.max(np.abs(delta)/trust)))
            lift = bearing_lift(vertices, cad, local.contact) if stage == "A" and cad_prior.blocked else None
            if np.linalg.norm(step) < 2e-5 and lift is None:
                break
            improved = False
            proposals = [(scale, step*scale, "gn") for scale in (1., .5, .25, .125)]
            if lift is not None:
                shift = np.r_[np.zeros(model.lower_count), lift@body.model_to_chair.numpy()]
                proposals[-1] = (1., shift, "bearing_lift")
            for scale, increment, source in proposals:
                if deadline is not None and perf_counter() >= deadline:
                    log["timed_out"] = True
                    return accepted, log
                trial = np.clip(x+increment, -bound, bound)
                # Stage B constrains net movement rather than each axis independently.
                if stage == "B":
                    np.multiply(trial[-3:], min(1., translation_limit/max(1e-12, np.linalg.norm(trial[-3:]))),
                                out=trial[-3:])
                    for joint in np.unique(model.rotation_ids[model.rotation_ids[:, 0] < 13, 0]):
                        ids = np.flatnonzero(model.rotation_ids[:, 0] == joint)
                        trial[ids] *= min(1., rot_limits[ids[0]]/max(1.e-12, np.linalg.norm(trial[ids])))
                ev = dict(stage=stage, iteration=iteration, scale=scale, proposal=source)
                log["events"].append(ev)
                (a, b), (base_a, base_b) = _joint_rows(model, np.stack((x, trial)), linear,cranial=cranial)
                ev.update(fixed_before=float(a@a), fixed_trial=float(b@b),
                          fixed_legacy_before=float(base_a@base_a), fixed_legacy_trial=float(base_b@base_b))
                descending = fixed_decrease(a, b)
                if not descending and not (recovering or cad_prior.blocked or self_prior.blocked):
                    log["fixed_rejected"] += 1
                    ev["decision"] = "fixed_correspondence"
                    continue
                qq, tt = (row[0].astype(np.float32) for row in model.unpack(trial[None, :]))
                v, j = _full(body, qq, tt)
                began = perf_counter()
                safe, old_hits, new_hits = _path_ok(neighborhood, rig, body, (q, t, vertices), (qq, tt, v),
                                                   active_regions, optimized=optimized)
                log["nearfield_s"] += perf_counter()-began
                ev.update(scoped_old_hits=old_hits, scoped_new_hits=new_hits)
                if not safe:
                    ev["decision"] = "nearfield"
                    log["nearfield_backtracks"] += 1
                    continue
                if v[:, 2].min() < min(-SURFACE_EPS_M, vertices[:, 2].min()):
                    ev["decision"] = "ground"
                    continue
                began = perf_counter()
                cad_report = check_meshes(v, faces, cad, body_opening_edges=SMPLX_MOUTH_BOUNDARY_EDGES)
                cad_next = cad_violation(v, faces, cad, cad_report)
                log["cad_s"] += perf_counter()-began
                ev["cad_before"], ev["cad_trial"] = asdict(cad_prior), asdict(cad_next)
                cad_allowed = (not (cad_regions(cad_report,verifier.face_labels,vertex_labels)-
                                   cad_regions(current_cad_report,verifier.face_labels,vertex_labels))
                               and (cad_prior.blocked or not cad_next.blocked)) if recovering else passes_transition(
                                   cad_prior,cad_next,allow_unchanged=True)
                if cad_report["status"] == "uncertain" or not cad_allowed:
                    ev["decision"] = "cad"
                    continue
                begun = perf_counter()
                crossings = (trial_self_pairs(verifier, v, qq, tt, local.contact) if optimized
                             else _crossing_receipt(verifier, v, qq, tt, local.contact))
                trial_regions = {tuple(row) for row in crossings["new_label_pairs"]}
                if optimized and trial_regions-active_regions:
                    log["exact_self_trial_s"] = log.get("exact_self_trial_s", 0.)+perf_counter()-begun
                    ev["decision"] = "self"
                    continue
                self_next = self_violation(v, faces, crossings["new_pairs"])
                log["exact_self_trial_s"] = log.get("exact_self_trial_s", 0.)+perf_counter()-begun
                ev["self_before"], ev["self_trial"] = asdict(self_prior), asdict(self_next)
                if trial_regions-active_regions or (not recovering and not passes_transition(self_prior, self_next, allow_unchanged=True)):
                    ev["decision"] = "self"
                    continue
                geometric_progress = any(old.blocked and passes_transition(old, new)
                                         for old, new in ((cad_prior, cad_next), (self_prior, self_next)))
                if net_escape:
                    next_debt = contact_debt(v,cad,local.contact)
                    if not contacts_preserved(debt,next_debt):
                        ev["decision"] = "protected_contact"
                        continue
                    if articulated_contact:
                        exact_next = [r['status'] for r in verifier.evaluate(qq,tt,cad,local.contact)['contacts']]
                        if any(a=='pass' and b!='pass' for a,b in zip(exact_contact,exact_next,strict=True)):
                            ev["decision"] = "protected_contact"
                            continue
                if recovering:
                    ev.update(contact_debt_mm=debt, trial_contact_debt_mm=next_debt)
                    if not escape_progress((cad_prior,self_prior),(cad_next,self_next),debt,next_debt):
                        ev["decision"] = "net_escape_no_progress"
                        continue
                elif not descending and not geometric_progress:
                    log["fixed_rejected"] += 1
                    ev["decision"] = "fixed_correspondence"
                    continue
                if support is not None and not support(v, j, ev):
                    ev["decision"] = "support"
                    continue
                x, q, t, vertices = trial, qq, tt, v
                cad_prior, self_prior, active_regions = cad_next, self_next, trial_regions
                current_cad_report = cad_report
                if net_escape:
                    debt = next_debt
                    if articulated_contact:
                        exact_contact = exact_next
                linear = probes = None
                accepted.append((q, t))
                ev["decision"] = "accepted"
                ev["merit"] = "net_escape" if recovering else "fixed" if descending else "geometry"
                if not (cad_prior.blocked or self_prior.blocked) and vertices[:, 2].min() >= -SURFACE_EPS_M:
                    started = perf_counter()
                    proof = verifier.evaluate(q, t, cad, local.contact)
                    log["exact_steady_s"] = log.get("exact_steady_s", 0.)+perf_counter()-started
                    if settled(proof):
                        log["steady_stop"] = "recovered"
                        return accepted, log
                improved = True
                break
            damping = (next_damping(damping,improved,recovering) if net_escape else
                       max(damping*.7, 5.e-5) if improved else damping*4)
            misses = 0 if improved else misses+1
            if misses == 3:
                if not recovering:
                    break
    return accepted, log
