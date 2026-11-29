"""Small upward restart for otherwise valid elevated-foot contacts."""

import numpy as np

from .robust_refiner import _decode, _summary


def is_eligible(graph, report):
    """Only try a translation when collision is the sole remaining gate."""
    feet = {"left_sole", "right_sole"}
    return (len(graph) == 2 and {edge["body_part"] for edge in graph} == feet
            and all(edge["role"] == "support" and edge["surface"] != "ground" for edge in graph)
            and report["cad"]["status"] == "fail"
            and report["self_intersection"]["new_pair_count"] == 0
            and report["ground_min_mm"] >= -.0001
            and all(report["checks"][key] == "pass" for key in ("contacts", "support", "naturalness")))


def lift(body, verifier, cad, graph, q, t, report):
    """Try at most three observed support-normal offsets and certify the original mesh."""
    trace = []
    if not is_eligible(graph, report):
        return None, trace
    collision = report["cad"]
    pairs = np.asarray(collision["surface_pairs"], dtype=int)
    if not len(pairs) or collision["inside_cad_vertices"]:
        return None, trace
    faces = pairs[:, 0]
    labels = verifier.face_labels[faces]
    mesh = _decode(body, q, t)[0]
    penetration = 0.
    covered = np.zeros(len(faces), dtype=bool)
    for edge in graph:
        group = [7, 10] if edge["body_part"] == "left_sole" else [8, 11]
        active = np.isin(labels, group)
        covered |= active
        if not active.any():
            continue
        points = mesh[np.unique(body.faces[faces[active]])]
        nearest = cad.nearest(points, edge["surface"])
        if np.any(nearest.normal[:, 2] < .94) or np.ptp(nearest.closest_m[:, 2]) > .003:
            return None, trace
        penetration = max(penetration, float(np.max(nearest.closest_m[:, 2] - points[:, 2])))
    if not covered.all() or not 0. < penetration <= .0055:
        return None, trace
    axes = body.model_to_chair.numpy().T
    for margin in (.00025, .00065, .00115):
        move = penetration + margin
        adjusted = np.asarray(t + axes @ [0., 0., move], dtype=np.float32)
        verdict = verifier.evaluate(q, adjusted, cad, graph)
        trace.append(dict(stage="A", route="terminal_sole_clearance", move_mm=1000.*move,
                          witness_depth_mm=1000.*penetration, certificate=_summary(verdict)))
        if verdict["status"] == "pass":
            return (q, adjusted, verdict), trace
    return None, trace
