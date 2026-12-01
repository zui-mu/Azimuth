"""Adaptive support trial gate using the original force and moment LP."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .acceptance import contact_measurement, estimated_com, support_equilibrium


TARGET_MM = 10.
TOLERANCE_MM = .125
HIGH_MARGIN_RETAIN = .80
_angles = np.arange(8)*np.pi/4
_directions = np.c_[np.cos(_angles), np.sin(_angles), np.zeros(8)]


@dataclass(frozen=True)
class Margin:
    feasible: bool
    mm: float | None


@dataclass
class SupportGate:
    peak: float | None = None
    current: float | None = None

    @property
    def floor(self):
        if self.peak is None:
            return None
        if self.peak < TARGET_MM:
            return self.peak
        return max(TARGET_MM, self.current*HIGH_MARGIN_RETAIN)

    def accepts(self, margin):
        floor = self.floor
        return floor is None or (margin.feasible and margin.mm >= floor-TOLERANCE_MM)

    def record(self, margin):
        if margin.feasible:
            self.current = margin.mm
            self.peak = max(margin.mm, self.peak if self.peak is not None else 0.)


def contact_hull(points, normals):
    """Keep extremes of a coplanar group when every point has the same rays.

    Interior rays are convex combinations of the extremes with the same total
    group load. Do not approximate normals or merge independently loaded edges.
    """
    points, normals = np.asarray(points, float), np.asarray(normals, float)
    indices = np.arange(len(points))
    if len(points) <= 2 or not np.all(normals == normals[0]):
        return indices
    centered = points-points[0]
    if np.abs(centered @ normals[0]).max() > 1.e-12:
        return indices
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    plane = centered @ vh[:2].T
    if s[0] <= 1.e-12:
        return indices[:1]
    if s[1] <= 1.e-12:
        return np.unique([plane[:, 0].argmin(), plane[:, 0].argmax()])
    try:
        return np.sort(ConvexHull(plane).vertices)
    except QhullError:
        return indices


def measure(vertices, joints, cad, contacts):
    rows = [contact_measurement(vertices, cad, edge) for edge in contacts if edge["role"] == "support"]
    if not rows or any(row["status"] != "pass" for row in rows):
        return Margin(False, None)
    points, normals, groups = [], [], []
    for i, row in enumerate(rows):
        p, n = np.asarray(row["points_m"]), np.asarray(row["normals"])
        keep = contact_hull(p, n)
        points.extend(p[keep])
        normals.extend(n[keep])
        groups.extend([f"{i}:{row['body_part']}"]*len(keep))
    com = estimated_com(joints)

    def feasible(test_com):
        return support_equilibrium(test_com, points, normals, groups=groups)["status"] == "pass"

    if not feasible(com):
        return Margin(False, None)
    lo, hi = 0., .256
    for _ in range(12):
        mid = (lo+hi)/2
        if all(feasible(com+mid*d) for d in _directions):
            lo = mid
        else:
            hi = mid
    return Margin(True, lo*np.cos(np.pi/8)*1000)


def start_support(vertices, joints, cad, contacts, log, *, measure_margin=measure):
    gate = SupportGate()
    start = perf_counter()
    initial = measure_margin(vertices, joints, cad, contacts)
    log["support_s"] += perf_counter()-start
    log["support_initial"] = dict(feasible=initial.feasible, margin_mm=initial.mm)
    gate.record(initial)

    def check(v, j, event):
        started = perf_counter()
        margin = measure_margin(v, j, cad, contacts)
        log["support_s"] += perf_counter()-started
        log["support_checks"] += 1
        allowed = gate.accepts(margin)
        event.update(support_feasible=margin.feasible, support_floor_mm=gate.floor,
                     support_margin_mm=margin.mm)
        if allowed:
            gate.record(margin)
        else:
            log["support_rejected"] += 1
        return allowed

    return check
