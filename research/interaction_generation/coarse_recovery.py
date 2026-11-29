"""Failure-only bearing recovery using coarse rotations and original contact geometry."""

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .coarse_foundation_retry import _solve_staged
from .robust_refiner import (_Problem, _VIEW, _decode, _directions, _rank, _small_search, _summary,
                             RefinementConfig)
from .solver import SolverConfig, solve
from .solver_core import sample_atlas


_AXIAL_LINKS = ((1, 4), (2, 5), (7, 10), (8, 11), (16, 18), (17, 19), (20, 28), (21, 43))


def soften_twist(rotvec, bone_axis, *, threshold_deg=35., max_adjustment_deg=16.):
    """Reduce excessive local twist while retaining the immediate bone direction."""
    axis = np.asarray(bone_axis, dtype=float)
    axis /= np.linalg.norm(axis)
    rotation = Rotation.from_rotvec(rotvec)
    quaternion = rotation.as_quat()
    # R = swing * twist about the unposed local bone axis.
    amount = 2. * np.arctan2(quaternion[:3] @ axis, quaternion[3])
    amount = (amount + np.pi) % (2. * np.pi) - np.pi
    limit = np.deg2rad(threshold_deg)
    if abs(amount) <= limit:
        return rotvec
    change = np.sign(amount) * min(abs(amount) - limit, np.deg2rad(max_adjustment_deg))
    return (rotation * Rotation.from_rotvec(-change * axis)).as_rotvec()


def _softened(q, body):
    rest = body.rest_joints.numpy()
    fixed = q.copy()
    for joint, child in _AXIAL_LINKS:
        fixed[joint] = soften_twist(q[joint], rest[child] - rest[joint])
    return fixed


def _surface_start(body, cad, graph, q, t):
    mesh, joints = _decode(body, q, t)
    basis = body.model_to_chair.numpy().T
    elevated = [e for e in graph if e["surface"] != "ground" and e["body_part"].endswith("_sole")]
    if len(elevated) == len(graph) == 2:
        heights = []
        for edge in elevated:
            points = mesh[edge["samples"]]
            hit = cad.nearest(points, edge["surface"])
            if np.median(hit.normal[:, 2]) < .85:
                return t
            heights.append(float(np.quantile(hit.closest_m[:, 2] - points[:, 2], .72)))
        offset = np.clip(max(heights) + .004, -.065, .145)
        return np.asarray(t + basis @ [0., 0., offset], dtype=np.float32)
    palms = [e for e in graph if e["surface"] != "ground" and e["body_part"].endswith("_palm")]
    if palms:
        targets = [cad.nearest(mesh[e["samples"]], e["surface"]).closest_m.mean(axis=0) for e in palms]
        direction = joints[0, :2] - np.mean(targets, axis=0)[:2]
        norm = np.linalg.norm(direction)
        if norm > .05:
            return np.asarray(t + basis @ np.r_[.075 * direction / norm, 0.], dtype=np.float32)
    return t


def constrained_restart(body, verifier, cad, graph, q, t, incumbent, *, config=RefinementConfig()):
    """Try at most two alternative coarse starts, followed by clearance and reattachment."""
    trace = []
    if any(edge["role"] != "support" for edge in graph):
        raise ValueError("Bearing restart expects a resolved support-only graph.")
    if not graph:
        return None, trace
    original_directions = _directions(_decode(body, q, t)[1])
    options = []
    shifted = _surface_start(body, cad, graph, q, t)
    softened = _softened(q, body)
    for route, nq, nt in (("support_offset", q, shifted), ("soften_axial_twist", softened, t),
                           ("combined", softened, shifted)):
        if (np.array_equal(q, nq) and np.array_equal(t, nt)) or any(
                np.array_equal(a[0], nq) and np.array_equal(a[1], nt) for _, a in options):
            continue
        check = verifier.evaluate(nq, nt, cad, graph)
        trace.append(dict(stage="A", route=route, phase="seed", certificate=_summary(check)))
        if check["status"] == "pass":
            return (nq, nt, check), trace
        options.append((route, (nq, nt, check)))
    if not options:
        options.append(("best_endpoint", incumbent))
    options.sort(key=lambda item: _rank(item[1][2], *item[1][:2], q, t))
    atlas = sample_atlas(body)
    settings = replace(config, stage_a_joint_deg=23., root_limit_m=max(.16, config.root_limit_m))
    accepted = []
    for route, (nq, nt, check) in options[:2]:
        for phase, contact, joint_budget in (("clear_depth", 0., 23.), ("restore_support", 1.85, 24.),
                                              ("close_support_window", 3.5, 24.8)):
            mesh = _decode(body, nq, nt)[0]
            problem = _Problem(body, verifier, cad, atlas, graph, check, mesh, nq, nt, q, t,
                               original_directions, "A", settings, True, directional=True)
            rq, rt, cost = _solve_staged(problem, check, contact, joint_budget)
            cert = verifier.evaluate(rq, rt, cad, graph)
            trace.append(dict(stage="A", route=route, phase=phase, cost=cost, certificate=_summary(cert)))
            if cert["status"] == "pass":
                accepted.append((rq, rt, cert))
                break
            if phase == "close_support_window":
                micro = _small_search(body, verifier, cad, graph, rq, rt, cert, q, settings, "A")
                if micro is not None:
                    trace.append(dict(stage="A", route=route, phase="micro", certificate=_summary(micro[2])))
                    if micro[2]["status"] == "pass":
                        accepted.append(micro)
                break
            nq, nt, check = rq, rt, cert
    return min(accepted, key=lambda a: _rank(a[2], *a[:2], q, t), default=None), trace


def contact_graph_reseed(body, verifier, cad, graph):
    """Bounded support-only fallback, audited under the caller's exact requirements."""
    if not graph or any(edge["role"] != "support" for edge in graph):
        return None, []
    # The weak description can only name "back". The unchanged supplied sampling
    # region and contact window are applied by the exact gate below.
    rows = [dict(body_parts=["back" if edge["body_part"] == "upper_torso" else edge["body_part"]],
                 surface_candidates=[edge["surface"]], role="support", visibility="visible", view_id="main")
            for edge in graph]
    sketch = dict(schema_version=1, interaction_id="bearing", record_kind="image_observation", source="fixture",
                  views=[dict(view_id="main", image_size=[640, 480], axes="x_right_y_down")],
                  hypotheses=[dict(id="bearing", contacts=rows)])

    def exact(q, t, _):
        report = verifier.evaluate(q, t, cad, graph)
        return report["status"] == "pass", {}

    started = perf_counter()
    result = solve(body, verifier, cad, sketch, {}, _VIEW["view_axes"],
                   config=SolverConfig(max_starts=8, fast_acceptance=True), extra_accept=exact)
    found = None
    if result["solutions"]:
        best = result["solutions"][0]
        report = verifier.evaluate(best.q, best.t, cad, graph)
        if report["status"] == "pass":
            found = best.q, best.t, report
    return found, [dict(stage="A", route="contact_graph_reseed", status=result["status"],
                        starts_used=result["starts_used"], elapsed_s=perf_counter()-started,
                        certificate=_summary(found[2]) if found is not None else None)]
