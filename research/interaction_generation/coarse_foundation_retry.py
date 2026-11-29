"""Failure-only continuation of P0's coarse-anchored bearing solve."""

from copy import copy
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .acceptance import CONTACT_GAP_M, estimated_com
from .geometry import SURFACE_EPS_M, _triangle_relation
from .solver_core import SparseSkin


_STAGES = (("clearance", .35, 20.), ("recover_bearing", 1.25, 22.),
           ("close_window", 3.5, 24.5))
_MAX_JOINT_RAD = np.deg2rad(25.)
_INNER_STEPS = 12


def _contact_window(points, closest, normals, edge):
    """Penalize a shortfall in viable finite-surface samples on the exterior."""
    delta = points - closest
    distance = np.linalg.norm(delta, axis=-1)
    signed = (delta * normals).sum(axis=-1)
    window = float(edge.get("max_gap_m", CONTACT_GAP_M))
    exterior = min(.001, .15 * window)
    gap = np.maximum(distance - .80 * window, 0.)
    depth = np.maximum(exterior - signed, 0.)
    per_sample = np.hypot(gap, depth)
    count = points.shape[1]
    required = max(min(3, count), int(np.ceil(.15 * count)))
    # A small reserve reduces flipping at the exact sample-count boundary.
    desired = min(count, required + int(np.ceil(.05 * count)))
    return np.sort(per_sample, axis=1)[:, :desired] / np.sqrt(desired)


def _horizontal_support_hull(report):
    """The COM needs to project into the contact hull for coplanar upward support."""
    if report["checks"]["support"] == "pass" or report["checks"]["contacts"] != "pass":
        return None
    points = np.asarray([p for row in report["contacts"] for p in row["points_m"]])
    normals = np.asarray([n for row in report["contacts"] for n in row["normals"]])
    if len(points) < 3 or np.ptp(points[:, 2]) > .003 or np.any(normals[:, 2] < .995):
        return None
    try:
        return ConvexHull(points[:, :2]).equations
    except QhullError:
        return None


def _solve_staged(problem, report, contact_weight, joint_budget):
    # Keep P0's guards and active witnesses, assembled with the bearing graph.
    # Remove only its contact residual on a copy and replace it with the window.
    geometry = copy(problem)
    geometry.contacts = geometry.contact_ids = ()
    staged = copy(problem)
    staged.limits = np.maximum(problem.limits, np.deg2rad(joint_budget))
    hull = _horizontal_support_hull(report)
    seed = problem.variables()

    def residual(x, decoded, state):
        q, _, vertices, joints = decoded
        entries, *witness_state = state
        terms = [geometry.residual(x, decoded, ((), *witness_state))]
        terms.append(.065 * (x - seed))
        for edge, slots, (closest, normals, attached, _) in zip(
                problem.contacts, problem.contact_ids, entries, strict=True):
            if attached is not None:
                raise ValueError("A moving body surface cannot bear Stage A load.")
            terms.append(contact_weight * _contact_window(vertices[:, slots], closest, normals, edge))
        if hull is not None:
            com = estimated_com(np.moveaxis(joints, 1, 0))[:, :2]
            terms.append(2.5 * np.maximum(com @ hull[:, :2].T + hull[:, 2] + .002, 0.))
        # Reapply the verifier's knee convention to the proposals, including off-axis seeds.
        knee = Rotation.from_rotvec(q[:, [4, 5]].reshape(-1, 3)).as_matrix()
        bend = np.arctan2(knee[:, 2, 1], knee[:, 1, 1]).reshape(-1, 2)
        terms.append(.20 * (np.maximum(np.deg2rad(-6.) - bend, 0.)
                            + np.maximum(bend - np.deg2rad(153.), 0.)))
        return np.concatenate(terms, axis=1)

    staged.residual = residual
    return staged.solve(_INNER_STEPS)


def _angular_delta(q, coarse_q):
    return (Rotation.from_rotvec(coarse_q).inv() * Rotation.from_rotvec(q)).magnitude()


def _blockers(report):
    cad = report["cad"]
    return dict(cad_pairs=cad["surface_pair_count"], inside_body=cad["inside_body_vertices"],
                inside_cad=cad["inside_cad_vertices"],
                blocking_self=report["self_intersection"]["new_pair_count"],
                ground_min_mm=report["ground_min_mm"], checks=report["checks"])


def _clearance_rank(report):
    blockers = _blockers(report)
    floor_mm = max(0., -blockers["ground_min_mm"] - 1000. * SURFACE_EPS_M)
    checks = report["checks"]
    return (np.sqrt(blockers["cad_pairs"] + blockers["inside_body"] + blockers["inside_cad"])
            + 2. * np.sqrt(blockers["blocking_self"]) + floor_mm
            + 4. * sum(checks[key] != "pass" for key in ("contacts", "support", "naturalness")))


def _small_self_block(report):
    return (report["cad"]["status"] == "pass"
            and 0 < report["self_intersection"]["new_pair_count"] <= 2
            and report["ground_min_mm"] >= -1000. * SURFACE_EPS_M
            and all(report["checks"][key] == "pass" for key in ("contacts", "support", "naturalness")))


def _small_self_proposals(body, problem, report):
    """Shortlist four distinct joint axes on the actual blocking faces."""
    faces = body.faces[np.asarray(report["self_intersection"]["new_pairs"], dtype=int)]
    ids = np.unique(faces)
    slots = np.searchsorted(ids, faces)
    seed = problem.variables()
    axes = np.eye(problem.size)[:problem.length]
    tried = set()
    skin = SparseSkin(body, ids)
    for degrees in (.25, .5, 1., 2.):
        shift = np.deg2rad(degrees) * np.vstack((axes, -axes))
        x = np.stack([problem.clip(seed + delta) for delta in shift])
        q, t = problem.unpack(x)
        vertices, _ = skin.evaluate(q, t)
        for i, pair_triangles in enumerate(vertices[:, slots]):
            axis = i % problem.length
            if axis not in tried and all(not _triangle_relation(a, b)[0] for a, b in pair_triangles):
                tried.add(axis)
                yield q[i].astype(np.float32), t[i].astype(np.float32), degrees
                if len(tried) == 4:
                    return


def retry_foundation(verifier, cad, bearing, coarse_q, coarse_t, candidate, *, make_problem):
    """Return an exact bearing candidate and trace from at most six local solves.

    `candidate` is P0's (q, t, bearing certificate). The caller binds the same
    body, CAD, sample atlas, bearing graph and coarse anchors in
    `make_problem(q, t, certificate, *, directional)`, which returns P0's
    Stage A local problem with its arm clearance DOFs enabled. A case with
    just one or two blocking self pairs can use up to four small probes.
    The closure's
    P0 configuration bounds root movement. A newly certified pass must also
    be within 25 degrees of the input coarse rotation at every joint.
    """
    if candidate[2]["status"] == "pass":
        return candidate, []
    if (not cad.closed or not bearing
            or any(edge["role"] != "support" or edge["surface"] in {"left_thigh", "right_thigh"}
                   for edge in bearing)):
        return None, []

    trace = []
    best = current = candidate
    best_rank = _clearance_rank(candidate[2])

    def certify(nq, nt, phase, attempt, started, **detail):
        exact = verifier.evaluate(nq, nt, cad, bearing)
        angles = _angular_delta(nq, coarse_q)
        direct = exact["status"] == "pass" and angles.max() < _MAX_JOINT_RAD - 1e-8
        failures = [{k: row[k] for k in ("body_part", "surface", "close_count",
                                          "sample_count", "min_distance_mm")}
                    for row in exact["contacts"] if row["status"] != "pass"]
        trace.append(dict(
            stage="A", route="coarse_foundation_retry", phase=phase, round=attempt,
            certificate=dict(status=exact["status"], **_blockers(exact)), failed_contacts=failures,
            max_coarse_joint_deg=float(np.rad2deg(angles.max())),
            rms_coarse_joint_deg=float(np.rad2deg(np.sqrt(np.mean(angles ** 2)))),
            coarse_root_drift_mm=float(1000. * np.linalg.norm(nt - coarse_t)),
            direct=bool(direct), wall_s=perf_counter() - started, **detail,
        ))
        return (nq, nt, exact), direct

    if _small_self_block(candidate[2]):
        started = perf_counter()
        problem = make_problem(*candidate, directional=True)
        for attempt, (nq, nt, degrees) in enumerate(_small_self_proposals(verifier.body, problem, candidate[2])):
            proposal, direct = certify(nq, nt, "self_pair_probe", attempt, started, step_deg=degrees)
            if direct:
                return proposal, trace
            started = perf_counter()

    for stage, weight, joint_budget in _STAGES:
        for attempt in range(2):
            started = perf_counter()
            q, t, report = current
            problem = make_problem(q, t, report, directional=True)
            nq, nt, cost = _solve_staged(problem, report, weight, joint_budget)
            current, direct = certify(nq, nt, stage, attempt, started,
                                      contact_weight=weight, cost=float(cost))
            if direct:
                return current, trace
            rank = _clearance_rank(current[2])
            if rank < best_rank and trace[-1]["max_coarse_joint_deg"] < 25.:
                best, best_rank = current, rank
        current = best
    return None, trace
