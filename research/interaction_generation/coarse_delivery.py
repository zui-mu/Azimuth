"""P1.5 delivery refinement with explicit direct and fallback policies."""

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from . import robust_refiner
from .coarse_recovery import constrained_restart, contact_graph_reseed
from .coarse_terminal_lift import lift
from .solver_core import sample_atlas


PRESERVE = "preserve"
ALLOW_FALLBACK = "allow_fallback"
PRESERVE_MAX_DEG = 25.


def _angular_delta(a, b):
    return np.rad2deg((Rotation.from_rotvec(a).inv() * Rotation.from_rotvec(b)).magnitude())


def _recover_upper(body, verifier, cad, graph, base, cw, trace):
    from .coarse_surface_hands import candidates

    pq, pt = base["q"], base["t"]
    coarse_joints = robust_refiner._decode(body, cw, pt)[1]
    arm_frame = robust_refiner._arm_frame(coarse_joints[None])
    directions = robust_refiner._directions(coarse_joints)
    atlas = sample_atlas(body)
    config = robust_refiner.RefinementConfig()
    ranked = []

    def score(q, report):
        frame = robust_refiner._arm_frame(robust_refiner._decode(body, q, pt)[1][None])
        outward = np.maximum(frame[2] - arm_frame[2], 0.).sum()
        pole = np.linalg.norm(frame[1] - arm_frame[1])
        return robust_refiner._upper_rank(report) + (float(outward), float(pole), float(_angular_delta(cw, q).mean()))

    for index, (q, info) in enumerate(candidates(body, verifier, cad, graph, pq, pt, cw, include_rejected=True)):
        report = verifier.evaluate(q, pt, cad, graph)
        trace.append(dict(stage="B", route="exterior_pole_ik", round=index,
                          seed=info, certificate=robust_refiner._summary(report)))
        if robust_refiner._supports_held(report):
            ranked.append((score(q, report), q, report))
    ranked.sort(key=lambda item: item[0])
    if ranked and ranked[0][2]["status"] == "pass":
        return ranked[0][1], pt, ranked[0][2]
    accepted = []
    for index, (_, seed, initial) in enumerate(ranked[:2]):
        q, report = seed, initial
        # Arms follow the surface IK seed, while the lower-body budget is
        # measured from the already verified load-bearing foundation.
        anchor = seed.copy()
        anchor[list(robust_refiner._MICRO)] = pq[list(robust_refiner._MICRO)]
        for iteration in range(4):
            mesh = robust_refiner._decode(body, q, pt)[0]
            problem = robust_refiner._Problem(body, verifier, cad, atlas, graph, report, mesh,
                        q, pt, anchor, pt, directions, "B", config, False, directional=True,
                        arm_frame=arm_frame)
            q, _, cost = problem.solve(config.inner_steps)
            report = verifier.evaluate(q, pt, cad, graph)
            trace.append(dict(stage="B", route="exterior_active_witness", seed_index=index,
                              round=iteration, cost=cost, certificate=robust_refiner._summary(report)))
            if report["status"] == "pass":
                accepted.append((score(q, report), q, report))
                break
            if iteration in (1, 3):
                micro = robust_refiner._small_search(body, verifier, cad, graph, q, pt, report,
                                                      anchor, config, "B")
                if micro is not None:
                    q, _, report = micro
                    trace.append(dict(stage="B", route="exterior_local_micro", seed_index=index,
                                      round=iteration, certificate=robust_refiner._summary(report)))
                    if report["status"] == "pass":
                        accepted.append((score(q, report), q, report))
                        break
    if accepted:
        _, q, report = min(accepted, key=lambda item: item[0])
        return q, pt, report
    return None


def refine(body, verifier, cad, q, t, contacts, *, mode=ALLOW_FALLBACK, shared_graph_fallback=None):
    """Refine a coarse pose through stable ingress and certified jaw cleanup."""
    from .stable_refiner import refine as stable_refine

    return stable_refine(body, verifier, cad, q, t, contacts, mode=mode,
                         shared_graph_fallback=shared_graph_fallback)


def _refine_once(body, verifier, cad, q, t, contacts, *, mode, shared_graph_fallback):
    """Run one P1.5 solve with the selected direct or fallback policy."""
    if mode not in (PRESERVE, ALLOW_FALLBACK):
        raise ValueError(f"Unknown delivery mode: {mode!r}")
    start = perf_counter()
    q, t = np.asarray(q, dtype=np.float32), np.asarray(t, dtype=np.float32)
    config = robust_refiner.RefinementConfig()
    if mode == PRESERVE:
        config = replace(config, seat_fallback_starts=0)
    baseline = robust_refiner.refine(body, verifier, cad, q.copy(), t.copy(), contacts, config=config)
    if any("samples" not in edge for edge in contacts):
        atlas = sample_atlas(body)
        contacts = [{**edge, "samples": edge["samples"] if "samples" in edge else atlas[edge["body_part"]].tolist()}
                    for edge in contacts]
    result = recover(body, verifier, cad, q, t, contacts, baseline,
                     mode=mode, shared_graph_fallback=shared_graph_fallback)
    route = (result["foundation"] or {}).get("route")
    fallback = (route in {"contact_seeded_fallback", "contact_graph_reseed"} or
                result["upper_init"] == "analytic_fallback")
    physical = result["status"] == "pass"
    maximum = float(_angular_delta(q, result["q"])[1:].max())
    direct = physical and not fallback and maximum <= PRESERVE_MAX_DEG
    return result | dict(wall_s=perf_counter() - start, delivery_mode=mode,
                         physical_passed=physical, delivered=direct if mode == PRESERVE else physical,
                         preserving_direct=direct, fallback_used=fallback, max_nonroot_delta_deg=maximum)


def recover(body, verifier, cad, q, t, contacts, baseline, *, mode=ALLOW_FALLBACK,
            shared_graph_fallback=None):
    """Use the already audited P0.5 result as an incumbent for one case."""
    if baseline["status"] == "pass" or not cad.closed:
        return baseline | {"p15_route": "p05_incumbent", "p15_trace": []}
    trace = []
    bearing = [edge for edge in contacts if edge["role"] == "support"]
    full_bearing = len(bearing) == len(contacts)
    base = baseline["foundation"]
    if base is None and bearing:
        incumbent = (baseline["q"], baseline["t"],
                      baseline["report"] if full_bearing else
                      verifier.evaluate(baseline["q"], baseline["t"], cad, bearing))
        found, details = constrained_restart(body, verifier, cad, bearing, q, t, incumbent)
        trace.extend(details)
        route = "coarse_multistart"
        if found is None and mode == ALLOW_FALLBACK:
            make = lambda: contact_graph_reseed(body, verifier, cad, bearing)
            found, details = (make() if shared_graph_fallback is None else shared_graph_fallback(make))
            trace.extend(details)
            route = "contact_graph_reseed"
        if found is not None:
            base = dict(q=found[0], t=found[1], route=route)
    if base is not None:
        base_q, base_t = base["q"], base["t"]
        report = verifier.evaluate(base_q, base_t, cad, contacts)
        upper = None
        if report["status"] == "pass":
            routed = (base_q, base_t, report)
        elif not full_bearing:
            routed = _recover_upper(body, verifier, cad, contacts, base, q, trace)
            upper = "exterior_pole_ik" if routed is not None else None
        else:
            routed = None
        if routed is not None:
            nq, nt, exact = routed
            if upper is not None and (not np.array_equal(nt, base_t) or
                    _angular_delta(base_q, nq)[list(robust_refiner._MICRO)].max() > 3.0001):
                raise ValueError("P1.5 upper route exceeded the verified foundation motion budget.")
            return baseline | dict(q=nq, t=nt, status="pass", report=exact, foundation=base,
                                   upper_init=upper, stage_a_passed=True, reason="p15_certified",
                                   p15_route=upper or base["route"], p15_trace=trace)
    if full_bearing:
        lifted, details = lift(body, verifier, cad, graph=contacts, q=baseline["q"], t=baseline["t"],
                               report=baseline["report"])
        trace.extend(details)
        if lifted is not None:
            nq, nt, exact = lifted
            route = "terminal_sole_clearance"
            return baseline | dict(q=nq, t=nt, status="pass", report=exact,
                                   foundation=dict(q=nq, t=nt, route=route), upper_init=None,
                                   stage_a_passed=True, reason="p15_certified", p15_route=route, p15_trace=trace)
    return baseline | {"p15_route": "unresolved", "p15_trace": trace}
