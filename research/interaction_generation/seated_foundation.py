"""Independent support-only seated proposals with exact frozen acceptance."""

from numbers import Integral
from time import perf_counter

import igl
import numpy as np
from scipy.spatial.transform import Rotation

from .acceptance import estimated_com
from .geometry import SURFACE_EPS_M
from .seat_reanchor import can_reanchor_left_sole, reanchor_left_sole
from .seeds import initial_poses
from .solver import (Candidate, SolverConfig, _cad_witness_vertices, _exact,
                     _exact_reason, _free_limb_seed, _ledger, _refine)
from .solver_core import LocalModel, sample_atlas


_PARTS = ("pelvis", "left_sole", "right_sole")
_AXES = np.array(((1., 0., 0.), (0., 0., 1.)))
_SIDE_AXES = np.array(((0., 1., 0.), (0., 0., -1.)))


def _contacts(cad, rows, atlas=None):
    indexed = {}
    for row in rows:
        part = row.get("body_part")
        if part not in _PARTS or row.get("role") != "support":
            raise ValueError("Foundation accepts only pelvis and both sole supports.")
        if part in indexed:
            raise ValueError(f"Duplicate foundation support: {part}.")
        surface = row.get("surface")
        if (surface != "ground" and surface not in cad.regions) or (part == "pelvis" and surface == "ground"):
            raise ValueError(f"Invalid finite foundation surface for {part}.")
        indexed[part] = dict(row)
        if atlas is not None and "samples" not in row:
            indexed[part]["samples"] = atlas[part].tolist()
    if set(indexed) != set(_PARTS):
        raise ValueError("Foundation needs a finite seat and both sole supports.")
    return [indexed[part] for part in _PARTS]


def _spread(ids, measure, count):
    sorted_ids = ids[np.argsort(measure[ids], kind="stable")]
    return sorted_ids[np.linspace(0, len(sorted_ids)-1, min(len(sorted_ids), count), dtype=int)]


def _guards(body, atlas):
    axes = body.model_to_chair.numpy().astype(float)
    rest = body.template.numpy() @ axes.T
    joints = body.rest_joints.numpy() @ axes.T
    w = body.weights.numpy()
    pelvis = (w[:, [0, 1, 2, 3]].sum(axis=1) > .58)
    pelvis &= np.abs(rest[:, 2]-joints[0, 2]) < .17
    pelvis &= rest[:, 1] < joints[0, 1] + .035
    posterior = _spread(np.flatnonzero(pelvis), rest[:, 1], 50)
    bottom = []
    for hip, knee in ((1, 4), (2, 5)):
        axis = joints[knee]-joints[hip]
        s = ((rest-joints[hip]) @ axis)/(axis @ axis)
        posterior_thigh = ((w[:, hip] > .54) & (.08 <= s) & (s < .88)
                           & (rest[:, 1] < joints[hip, 1] + .026))
        bottom.append(_spread(np.flatnonzero(posterior_thigh), s, 40))
    back = np.unique(np.r_[posterior, atlas["back"]])
    return np.unique(np.r_[posterior, *bottom, atlas["pelvis"]]), back


def _back_faces(cad, low, high):
    triangles = cad.triangles
    centers = triangles.mean(axis=1)
    depth = high[1]-low[1]
    return np.flatnonzero((cad.normals[:, 1] > .60)
                         & (centers[:, 1] <= low[1] + .30*depth)
                         & (centers[:, 2] > high[2]+.035)
                         & (triangles[:, :, 0].max(axis=1) > low[0]+.08)
                         & (triangles[:, :, 0].min(axis=1) < high[0]-.08))


class _FoundationModel(LocalModel):
    """Add finite chair and equilibrium proxies to the unchanged sparse optimizer."""

    def __init__(self, body, cad, atlas, contacts, q, t, ledger, guards, bounds,
                 back_faces, depth_fraction, *, witness_ids=(), triangle_pairs=(), polish=False):
        seat_guards, back_guards = guards
        vertices = np.unique(np.r_[atlas["collision"], seat_guards, back_guards, witness_ids]).astype(int)
        super().__init__(body, cad, dict(atlas, collision=vertices), contacts, (), _AXES,
                         q, t, ledger, triangle_pairs=triangle_pairs, direction_weight=0., polish=polish)
        self.seat_slots = self.collision[np.searchsorted(vertices, seat_guards)]
        self.back_slots = self.collision[np.searchsorted(vertices, back_guards)]
        self.seat_region = contacts[0]["surface"]
        self.low, self.high = bounds
        self.depth_target = self.low[1] + depth_fraction*(self.high[1]-self.low[1])
        self.back_faces = back_faces
        self.back_vertices = cad.faces[back_faces]
        self.floor_feet = all(row["surface"] == "ground" for row in contacts[1:])
        _, initial = self.skin.evaluate(q[None], t[None])
        self.ankles = initial[0, [7, 8], :2].copy()

    def correspondence(self, vertices):
        base = super().correspondence(vertices)
        seat = self.cad.nearest(vertices[self.seat_slots], self.seat_region)
        back = None
        if len(self.back_faces):
            _, local_ids, points = igl.point_mesh_squared_distance(
                vertices[self.back_slots], self.cad.vertices, self.back_vertices)
            back = (points, self.cad.normals[self.back_faces[local_ids]])
        return base, seat, back

    @staticmethod
    def _finite_penalty(sample, closest, normal, margin, weight):
        delta = sample-closest
        gap = (delta*normal).sum(axis=-1)
        edge = np.linalg.norm(delta-gap[..., None]*normal, axis=-1)
        return np.maximum(margin-gap, 0.) * np.maximum(1.-edge/.023, 0.) * weight

    def residual(self, x, state, decoded=None):
        decoded = self.decode(x) if decoded is None else decoded
        base, seat, back = state
        _, _, vertices, joints = decoded
        values = [super().residual(x, base, decoded)]
        values.append(self._finite_penalty(vertices[:, self.seat_slots], seat.closest_m,
                                          seat.normal, .0010, 3.6))
        if back is not None:
            values.append(self._finite_penalty(vertices[:, self.back_slots], *back, .007, 3.0))
        pelvis = vertices[:, self.layout[0]]
        values.append((pelvis[:, :, 1].mean(axis=1, keepdims=True)-self.depth_target)*.65)
        values.append(np.maximum(pelvis[:, :, 1] - (self.high[1]-.012), 0.) * 2.2)
        ankles = joints[:, [7, 8], :2]
        values.append((np.maximum(np.abs(ankles-self.ankles)-.080, 0.)*.45).reshape(len(x), -1))
        if self.floor_feet:
            # Approximate sagittal back limit of a two-height friction support set.
            # The exact verifier solves the full three-dimensional equilibrium.
            com = estimated_com(joints.swapaxes(0, 1))
            rear_pelvis = pelvis[:, :, 1].min(axis=1)
            rear_feet = np.mean([vertices[:, slots, 1].min(axis=1)
                                 for slots in self.layout[1:]], axis=0)
            reserve = .5*(rear_pelvis+rear_feet)-.23*self.high[2]+.046
            values.append(np.maximum(reserve-com[:, 1], 0.)[:, None]*2.1)
        return np.concatenate(values, axis=1)


def _valid(report):
    cad = report["cad"]
    return (report["status"] == "pass" and cad["status"] == "pass"
            and cad["surface_pair_count"] == cad["inside_body_vertices"] == cad["inside_cad_vertices"] == 0
            and report["self_intersection"]["new_pair_count"] == 0
            and report["support"]["status"] == "pass"
            and report["ground_min_mm"] >= -1000*SURFACE_EPS_M
            and all(row["status"] == "pass" for row in report["contacts"]))


def _rank(candidate):
    r = candidate.report
    cad = r["cad"]
    return (cad["status"] != "pass", sum(r["checks"][key] != "pass"
            for key in ("contacts", "support", "naturalness")),
            cad["surface_pair_count"] + cad["inside_body_vertices"] + cad["inside_cad_vertices"],
            r["self_intersection"]["new_pair_count"], max(-r["ground_min_mm"], 0.),
            candidate.cost)


def _different(a, b):
    ids = [0, 1, 2, 4, 5, 6, 9]
    delta = Rotation.from_rotvec(a.q[ids]).inv() * Rotation.from_rotvec(b.q[ids])
    return (np.linalg.norm((a.t-b.t)[[0, 2]]) > .027
            or np.rad2deg(delta.magnitude()).max() > 8.)


def find_foundations(body, verifier, cad, support_contacts, *, max_starts=8, max_iterations=28):
    """Return up to two different exact-pass foundations and all charged attempts."""
    if (isinstance(max_starts, bool) or not isinstance(max_starts, Integral)
            or not 0 <= max_starts <= 8):
        raise ValueError("Foundation budget must be an integer from 0 through 8.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral) or max_iterations < 1:
        raise ValueError("Foundation iterations must be a positive integer.")
    contacts = _contacts(cad, support_contacts)
    started = perf_counter()
    ledger = _ledger()
    results = dict(solutions=[], diagnostic=None, logs=[], starts_used=0, timing=ledger)
    if not max_starts:
        return results
    tick = perf_counter()
    atlas = sample_atlas(body)
    contacts = _contacts(cad, contacts, atlas)
    seat = cad.triangles[list(cad.regions[contacts[0]["surface"]])]
    bounds = (seat.min(axis=(0, 1)), seat.max(axis=(0, 1)))
    if np.any(bounds[1][:2]-bounds[0][:2] < .10):
        raise ValueError("The pelvis support must have a finite seat footprint.")
    guards = _guards(body, atlas)
    back = _back_faces(cad, *bounds)
    stock = initial_poses(body, cad, contacts, (), max_starts=8, seat_clearance=True)
    pitch = np.deg2rad(5.)
    cue = ({"segment": "torso", "direction_xy": [float(np.sin(pitch)), float(-np.cos(pitch))],
            "visibility": "visible", "view_id": "anatomical_side"},)
    inclined = initial_poses(body, cad, contacts, cue, max_starts=8, seat_clearance=False)
    config = SolverConfig(max_iterations=int(max_iterations))
    stock_config = SolverConfig(max_iterations=min(int(max_iterations),24))
    hand_mean = body.hand_mean.numpy()
    # Try a staggered stock stance and the two bounded shallow-incline seeds
    # before shifting the target seat depth or solving from an exact witness.
    schedule = [("stock", 3), ("inclined", 0), ("inclined", 1), ("stock", 0),
                ("guided", 3), ("guided", 0), ("guided", 1), ("guided", 5)]
    ledger["analytic_ik_s"] += perf_counter()-tick
    pending = []
    deferred = []
    previous = None

    while (schedule or pending or deferred) and len(results["logs"]) < max_starts and len(results["solutions"]) < 2:
        now = perf_counter()
        number = len(results["logs"])
        if pending:
            kind, parameter = pending.pop(0)
        elif deferred and number >= max(4, max_starts-2):
            kind, parameter = deferred.pop(0)
        elif schedule:
            kind, parameter = schedule.pop(0)
        else:
            kind, parameter = deferred.pop(0)
        origin = {"kind": kind}
        if kind == "trunk_lean":
            earlier = parameter
            q, t = earlier.q.copy(), earlier.t.copy()
            q[[3, 6, 9], 0] += np.deg2rad(6.)
            cost = initial_cost = earlier.cost
            trace = []
            origin.update(from_start=earlier.start, additional_native_spine_pitch_deg_each=6.)
        elif kind == "left_sole_reanchor":
            earlier, q, shift = parameter
            t = earlier.t.copy()
            origin.update(from_start=earlier.start, ankle_shift_m=shift)
            cost = initial_cost = earlier.cost
            trace = []
        elif kind == "witness":
            earlier = parameter
            exposed = _cad_witness_vertices(body, earlier.report)
            pairs = earlier.report["self_intersection"]["new_pairs"][:28]
            pelvis = next(r for r in earlier.report["contacts"] if r["body_part"]=="pelvis")
            x0, x1 = bounds[0][1], bounds[1][1]
            y = np.mean([point[1] for point in pelvis["points_m"]]) if pelvis["points_m"] else x1-.04
            depth = np.clip((y-x0)/(x1-x0), .74, .96)
            local = _FoundationModel(body, cad, atlas, contacts, earlier.q, earlier.t, ledger, guards,
                                     bounds, back, depth, witness_ids=exposed, triangle_pairs=pairs, polish=True)
            q,t,cost,initial_cost,trace = _refine(local,config)
            origin.update(from_start=earlier.start,sparse_extra_witness_vertices=len(exposed),
                          sparse_original_self_pairs=len(pairs))
        else:
            variant = parameter
            q,t = (inclined if kind == "inclined" else stock)[variant]
            q = _free_limb_seed(q, contacts, variant, hand_mean)
            exposed = () if previous is None or kind == "stock" else _cad_witness_vertices(body,previous)
            if kind == "guided":
                depth = (.91,.87,.89,.89,.86,.85,.90,.82)[variant]
                local = _FoundationModel(body,cad,atlas,contacts,q,t,ledger,guards,bounds,back,depth,
                                         witness_ids=exposed)
                origin["target_depth_fraction"] = depth
            else:
                active = dict(atlas,collision=np.unique(np.r_[atlas["collision"],exposed]).astype(int))
                local = LocalModel(body,cad,active,contacts,cue if kind == "inclined" else (),
                                   _SIDE_AXES if kind == "inclined" else _AXES,q,t,ledger)
            q,t,cost,initial_cost,trace = _refine(local,stock_config if kind == "stock" else config)
            origin.update(variant=variant,sparse_extra_witness_vertices=len(exposed))
        report = _exact(verifier, cad, contacts, q, t, ledger)
        previous = report
        start = f"foundation/{number}"
        candidate = Candidate(q, t, report, start, cost, features={"origin": origin})
        if _valid(report):
            if all(_different(candidate, other) for other in results["solutions"]):
                results["solutions"].append(candidate)
                status = "pass"
            else:
                status = "duplicate_pass"
        else:
            status = "exact_rejected"
            if results["diagnostic"] is None or _rank(candidate) < _rank(results["diagnostic"]):
                results["diagnostic"] = candidate
            blocking = report["self_intersection"]["new_label_pairs"]
            exact_near = (
                report["cad"]["status"] == "pass"
                and report["checks"]["contacts"] == report["checks"]["naturalness"] == "pass"
                and report["ground_min_mm"] >= -1000*SURFACE_EPS_M
                and all(row["surface"] == "ground" for row in contacts[1:])
            )
            left_foot_only = 0 < len(blocking) <= 4 and all(pair == [10, 10] for pair in blocking)
            if (kind == "stock" and exact_near and left_foot_only and
                    report["support"]["status"] != "pass" and number + 1 < max_starts):
                pending.append(("trunk_lean", candidate))
            elif kind != "left_sole_reanchor" and number + 1 < max_starts and can_reanchor_left_sole(report,contacts):
                tick = perf_counter()
                proposed = reanchor_left_sole(body, q, t, cad, contacts, report)
                ledger["analytic_ik_s"] += perf_counter()-tick
                if proposed is not None:
                    pending.append(("left_sole_reanchor", (candidate, *proposed)))
            if (kind not in {"witness","trunk_lean"} and
                    report["checks"]["contacts"] == report["checks"]["naturalness"] == "pass"
                    and report["cad"]["surface_pair_count"] <= 30 and len(blocking) <= 28):
                deferred.append(("witness", candidate))
                deferred.sort(key=lambda item: _rank(item[1]))
        results["logs"].append(dict(
            id=start, status=status, origin=origin, reasons=_exact_reason(report), checks=report["checks"],
            original_cad_pairs=report["cad"]["surface_pair_count"],
            inside_body_vertices=report["cad"]["inside_body_vertices"],
            inside_cad_vertices=report["cad"]["inside_cad_vertices"],
            blocking_self_pairs=report["self_intersection"]["new_pair_count"],
            ground_min_mm=report["ground_min_mm"],
            contacts=[{"body_part": row["body_part"], "close_count": row["close_count"],
                       "min_distance_mm": row["min_distance_mm"]} for row in report["contacts"]],
            trajectory=trace, initial_cost=initial_cost, final_cost=cost, elapsed_s=perf_counter()-now))
    results["starts_used"] = len(results["logs"])
    ledger["elapsed_s"] = perf_counter()-started
    return results
