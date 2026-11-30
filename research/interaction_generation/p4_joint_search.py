"""Opt-in P4 Gauss–Newton search against a fixed local geometric model."""

import copy
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .geometry import SURFACE_EPS_M, check_meshes
from .p4_nearfield import ChordRig, FaceNeighborhood, SCOPES, fixed_decrease, interval_safe, skin_chord_error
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


def _cad_counts(body, cad, vertices):
    from .acceptance import SMPLX_MOUTH_BOUNDARY_EDGES
    receipt = check_meshes(vertices, body.faces, cad, body_opening_edges=SMPLX_MOUTH_BOUNDARY_EDGES)
    return np.array([receipt[k] for k in ("surface_pair_count", "inside_body_vertices", "inside_cad_vertices")])


def _joint_rows(model, x, nearfield, *, base=None):
    state, skin, witnesses = nearfield
    if base is None:
        base = model.residual(x, state)
    if skin is None:
        return base
    q, t = model.unpack(x)
    vertices, _ = skin.evaluate(q, t)
    return np.column_stack((base, witnesses.residual(vertices)))


def _linearize(model, x, neighborhood, body, vertices, log):
    begun = perf_counter()
    decoded = model.decode(x[None, :])
    witnesses = neighborhood.witnesses(vertices)
    if len(witnesses.pairs):
        ids, inverse = np.unique(witnesses.support, return_inverse=True)
        skin = SparseSkin(body, ids)
        witnesses = type(witnesses)(witnesses.pairs, inverse.reshape(witnesses.support.shape), witnesses.axes)
    else:
        skin = None
    log["nearfield_s"] += perf_counter()-begun
    return model.correspondence(decoded[2][0]), skin, witnesses


def _path_ok(neighborhood, rig, body, current, trial):
    q, t, start = current
    u, s, end = trial
    feature = Rotation.from_rotvec(q[1:].astype(float)).as_matrix()-np.eye(3)
    offset = rig.corrective @ np.linalg.norm(feature.reshape(54, 9), axis=1)
    error = skin_chord_error(rig, u.astype(float)-q, offset) + 2e-6
    pairs = neighborhood.pairs(start, end, error=error)
    if not len(pairs):
        return True, 0, 0
    start_hits = neighborhood.crossings(start, pairs)
    end_hits = neighborhood.crossings(end, pairs)
    excess = end_hits.keys()-start_hits.keys()
    worse = any(depth > start_hits[pair]+SURFACE_EPS_M for pair, depth in end_hits.items() if pair in start_hits)
    if excess or worse:
        return False, len(start_hits), len(end_hits)
    fresh = np.array([p for p in pairs if tuple(p) not in start_hits], dtype=int).reshape(-1, 2)
    frames = {0.: start, 1.: end}

    def frame(weight):
        if weight not in frames:
            frames[weight], _ = _full(body, (1-weight)*q+weight*u, (1-weight)*t+weight*s)
        return frames[weight]

    return interval_safe(neighborhood, frame, error, 0., 1., fresh), len(start_hits), len(end_hits)


def run_joint(local, verifier, q, t, *, enabled_support=True, max_iterations=28, deadline=None,
              initial_certificate=None):
    """Return accepted poses and trial receipts. Caller supplies independent final certificates."""
    log = dict(nearfield_s=0., nearfield_backtracks=0, support_s=0., support_checks=0,
               support_rejected=0, fixed_rejected=0, cad_s=0., events=[], timed_out=False)
    body, cad = verifier.body, local.cad
    q, t = np.array(q, dtype=np.float32), np.array(t, dtype=np.float32)
    vertices, joints = _full(body, q, t)
    report = initial_certificate if initial_certificate is not None else verifier.evaluate(q, t, cad, local.contact)
    initial_self = report["self_intersection"]
    exclusions = verifier.baseline_pairs | verifier.intrinsic_patch_pairs
    for key in ("adjacent_joint_fold_pairs", "intrinsic_toe_pairs", "thigh_touch_pairs", "eyeball_shell_pairs"):
        exclusions = exclusions | set(map(tuple, initial_self.get(key, ())))
    scopes = SCOPES | {tuple(labels) for labels in initial_self["new_label_pairs"]}
    rest, _ = _full(body, np.zeros_like(q), np.zeros_like(t))
    neighborhood = FaceNeighborhood(body.faces, verifier.face_labels, scopes, excluded=exclusions, rest=rest)
    rig = ChordRig(body)
    cad_counts = np.array([report["cad"][key] for key in
                           ("surface_pair_count", "inside_body_vertices", "inside_cad_vertices")])
    accepted = [(q, t)]
    support = None
    if enabled_support:
        support = start_support(vertices, joints, cad, local.contact, log)
    a_budget = (2*max_iterations+2)//3
    for stage, budget in (("A", a_budget), ("B", max_iterations-a_budget)):
        model = copy.copy(local)
        model.q, model.t = q.astype(float), t.astype(float)
        if stage == "A":
            bearing = [(edge, ids) for edge, ids in zip(local.contact, local.layout, strict=True)
                       if edge["role"] == "support"]
            model.contact = [edge for edge, _ in bearing]
            model.layout = [ids for _, ids in bearing]
        model.rotation_ids, rot_limits, translation_limit = stage_variables(local.rotation_ids, stage, local.contact)
        model.lower_count = len(model.rotation_ids)
        model.free_rotations = local.free_rotations[np.isin(local.rotation_ids[:, 0], model.rotation_ids[:, 0])]
        model.dim = model.lower_count+3
        if stage == "A":
            rot_limits[model.free_rotations] = .09
        bound = np.r_[rot_limits, np.full(3, translation_limit)]
        trust = np.minimum(bound, np.r_[np.full(model.lower_count, .15), np.full(3, .025)])
        fd = .00015
        unit = np.eye(model.dim)
        x = np.zeros(model.dim)
        damping, misses = .006, 0
        for iteration in range(budget):
            if deadline is not None and perf_counter() >= deadline:
                log["timed_out"] = True
                return accepted, log
            linear = _linearize(model, x, neighborhood, body, vertices, log)
            probes = _joint_rows(model, np.vstack((x, x+unit*fd)), linear)
            r, jac = probes[0], (probes[1:]-probes[0]).T/fd
            delta = np.linalg.solve(jac.T@jac+damping*unit, -jac.T@r)
            step = delta/max(1., float(np.max(np.abs(delta)/trust)))
            if np.linalg.norm(step) < 2e-5:
                break
            improved = False
            for scale in (1., .5, .25, .125, .0625, .03125):
                if deadline is not None and perf_counter() >= deadline:
                    log["timed_out"] = True
                    return accepted, log
                trial = np.clip(x+step*scale, -bound, bound)
                # Stage B constrains net movement rather than each axis independently.
                if stage == "B":
                    np.multiply(trial[-3:], min(1., translation_limit/max(1e-12, np.linalg.norm(trial[-3:]))),
                                out=trial[-3:])
                    for joint in np.unique(model.rotation_ids[model.rotation_ids[:, 0] < 13, 0]):
                        ids = np.flatnonzero(model.rotation_ids[:, 0] == joint)
                        trial[ids] *= min(1., rot_limits[ids[0]]/max(1.e-12, np.linalg.norm(trial[ids])))
                ev = dict(stage=stage, iteration=iteration, scale=scale)
                log["events"].append(ev)
                base = fixed_rows(model, x, trial, linear[0])
                base_a, base_b = base
                a, b = _joint_rows(model, np.stack((x, trial)), linear, base=base)
                ev.update(fixed_before=float(a@a), fixed_trial=float(b@b),
                          fixed_legacy_before=float(base_a@base_a), fixed_legacy_trial=float(base_b@base_b))
                if not fixed_decrease(a, b) or not fixed_decrease(base_a, base_b):
                    log["fixed_rejected"] += 1
                    ev["decision"] = "fixed_correspondence"
                    continue
                qq, tt = (row[0].astype(np.float32) for row in model.unpack(trial[None, :]))
                v, j = _full(body, qq, tt)
                began = perf_counter()
                safe, old_hits, new_hits = _path_ok(neighborhood, rig, body, (q, t, vertices), (qq, tt, v))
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
                counts = _cad_counts(body, cad, v)
                log["cad_s"] += perf_counter()-began
                if np.any(counts > cad_counts):
                    ev["decision"] = "cad"
                    continue
                if support is not None and not support(v, j, ev):
                    ev["decision"] = "support"
                    continue
                x, q, t, vertices, cad_counts = trial, qq, tt, v, counts
                accepted.append((q, t))
                ev["decision"] = "accepted"
                improved = True
                break
            damping = max(damping*.7, 5.e-5) if improved else damping*4
            misses = 0 if improved else misses+1
            if misses == 3:
                break
    return accepted, log
