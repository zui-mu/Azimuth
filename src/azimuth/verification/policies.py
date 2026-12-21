"""Immutable versioned verification parameters. No caller-supplied overrides."""
from .mesh import TRIANGLE_TOLERANCE_M
from .rules import EXPANDED_DEPTH_MM, SEAT_WINDOW_MM

SURFACE_EPS_M = 1e-7
SMPLX_MOUTH_BOUNDARY_EDGES = 32  # StaticVerifier mouth boundary guard
PLACEMENT_DEPTH_MM = .1

SCHEMA = "azimuth.verification/1"
PENDING = ("self_intersection", "joint_limits", "contact", "statics")


def strategy(name):
    """New declarations per invocation. A caller cannot supply thresholds or a subset."""
    if name == "cad/1":
        return dict(required=["ground", "cad"], threads=2, ground_mm=1000*SURFACE_EPS_M,
                    cad=dict(max_pairs=0, max_inside_vertices=0, epsilon_m=SURFACE_EPS_M,
                             winding_abs_gt=.5, separated_opening_edges=SMPLX_MOUTH_BOUNDARY_EDGES))
    if name not in ("expanded/1", "placement/1"):
        raise ValueError("Unknown verification policy")
    expanded = name == "expanded/1"
    depth = EXPANDED_DEPTH_MM if expanded else PLACEMENT_DEPTH_MM
    return dict(required=["ground", "triangles", "samples"] + (["enclosure"] if expanded else []),
                threads=4 if expanded else 1, ground_mm=depth, samples_mm=depth,
                inset_mm=TRIANGLE_TOLERANCE_M*1000, max_hits=0, round_mm=None if expanded else 3,
                seat_window_mm=list(SEAT_WINDOW_MM) if expanded else None,
                winding_abs_gte=.5 if expanded else None)


def aggregate(states):
    """Conjunction across mandatory checks, relations or support sets."""
    states = tuple(states)
    if "FAIL" in states:
        return "FAIL"
    if not states or "NOT_CHECKED" in states:
        return "NOT_CHECKED"
    return "PASS" if all(s == "PASS" for s in states) else "UNCERTAIN"
