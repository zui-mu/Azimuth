"""Stable native pose ingress and certified terminal cleanup for coarse delivery."""

from time import perf_counter

import numpy as np

from . import coarse_delivery, jaw_cleanup


# A few double-precision ulps at unit rotation scale. Keep observable small
# components and the original rotation branch; no global angle rounding.
AXIS_ZERO_RAD = 8. * np.finfo(np.float64).eps


def canonical_pose(pose):
    """Discard only signed-zero and sub-resolution axis components."""
    q = np.array(pose, dtype=np.float32, copy=True)
    if q.shape != (55, 3) or not np.isfinite(q).all():
        raise ValueError("Expected finite native q[55,3].")
    changed = (np.abs(q) <= AXIS_ZERO_RAD) & ((q != 0.) | np.signbit(q))
    maximum = float(np.max(np.abs(q[changed]), initial=0.))
    q[changed] = 0.
    return q, dict(axis_zero_rad=float(AXIS_ZERO_RAD), normalized_components=np.argwhere(changed).tolist(),
                   max_change_rad=maximum, principal_branch_wrapped=False)


def _with_verdict(result, q, exact, seed, mode):
    physical = exact["status"] == "pass"
    drift = float(coarse_delivery._angular_delta(seed, q)[1:].max())
    preserving = physical and not result["fallback_used"] and drift <= coarse_delivery.PRESERVE_MAX_DEG
    return result | dict(q=q, report=exact, status=exact["status"], physical_passed=physical,
                         preserving_direct=preserving, max_nonroot_delta_deg=drift,
                         delivered=preserving if mode == coarse_delivery.PRESERVE else physical)


def refine(body, verifier, cad, q, t, contacts, *, mode=coarse_delivery.PRESERVE,
           shared_graph_fallback=None):
    started = perf_counter()
    seed, normalization = canonical_pose(q)
    result = coarse_delivery._refine_once(body, verifier, cad, seed, t, contacts, mode=mode,
                                          shared_graph_fallback=shared_graph_fallback)
    terminal = dict(applied=False, reason="complete_input_or_terminal")
    retry = dict(selected=False, reason="complete_input_or_terminal")
    if result["status"] != "pass":
        fixed, exact, terminal = jaw_cleanup.clean(
            body, verifier, cad, result["q"], result["t"], contacts, result["report"])
        if terminal["applied"]:
            result = _with_verdict(result, fixed, exact, seed, mode)
    if result["status"] != "pass":
        # Jaw blockers at ingress can obstruct the bearing-only stage before
        # the terminal cleanup can restore delivery. Retry once from the same
        # geometric seed with a locally certified jaw adjustment.
        opened, _, opening = jaw_cleanup.clean(body, verifier, cad, seed, t, contacts, result["raw_report"])
        retry = dict(selected=False, opening=opening)
        if opening["applied"]:
            alternative = coarse_delivery._refine_once(body, verifier, cad, opened, t, contacts, mode=mode,
                                                       shared_graph_fallback=shared_graph_fallback)
            alternative = _with_verdict(alternative, alternative["q"], alternative["report"], seed, mode)
            retry.update(selected=alternative["delivered"], status=alternative["status"],
                         p15_route=alternative.get("p15_route"),
                         trace=alternative["trace"], p15_trace=alternative["p15_trace"])
            if retry["selected"]:
                result = alternative | dict(raw_report=result["raw_report"],
                                            closed_jaw_trace=result["trace"],
                                            closed_jaw_p15_trace=result["p15_trace"])
    return result | dict(normalization=normalization, jaw_cleanup=terminal, jaw_ingress_retry=retry,
                         wall_s=perf_counter()-started)
