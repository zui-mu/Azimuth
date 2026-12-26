# Azimuth inference subset, pilot 5a0d358. No research imports.
"""Opt-in environment refinement of a sealed M1 pose, without scoring inputs."""

from dataclasses import dataclass
from time import perf_counter

import igl
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

from ..prediction.unified._core.collision import _body_regions
from .cad_exact import SMPLX_MOUTH_BOUNDARY_EDGES, check_meshes


@dataclass(frozen=True)
class Collision:
    depths: dict
    witnesses: frozenset


@dataclass(frozen=True)
class Environment:
    ground: float
    collision: Collision
    iou: float | None


def ground_targets(z, margin, limit):
    ordered = np.argsort(z, kind="stable")[:limit]
    ids = ordered[z[ordered] < 0]
    return ids, np.full(len(ids), margin)


def foot_can_pull(lowest, stations, protect, max_delta):
    return lowest < protect and max(stations) < protect and np.ptp(stations) <= max_delta


def accept_environment(before, after, iou_budget, epsilon):
    if before.iou is not None and before.iou - after.iou > iou_budget + 1e-12:
        return "iou_drop"
    if after.ground > before.ground + epsilon or (before.ground <= 1e-7 < after.ground):
        return "ground_deeper"
    if after.collision.witnesses - before.collision.witnesses:
        return "new_cad_collision"
    if any(value > before.collision.depths.get(key, 0.) + epsilon
           for key, value in after.collision.depths.items()):
        return "cad_deeper"
    return None


def _take_low(ids, z, count):
    return ids[np.argsort(z[ids], kind="stable")[:count]]


def _component_ids(cad):
    edges = np.concatenate((cad.faces[:, [0, 1]], cad.faces[:, [1, 2]], cad.faces[:, [2, 0]]))
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(cad.vertices),) * 2).tocsr()
    return connected_components(graph, directed=False, return_labels=True)[1]


def _body_part_ids(body):
    # Collapse small finger phalanges into their owning hand, and face into head.
    owner = np.arange(55)
    owner[22:25] = 15
    owner[25:40] = 20
    owner[40:55] = 21
    weights = body.weights.numpy()
    merged = np.stack([weights[:, owner == i].sum(axis=1) for i in range(22)], axis=1)
    return merged.argmax(axis=1), merged[body.faces].sum(axis=1).argmax(axis=1)


class Scene:
    def __init__(self, body, cad):
        if not cad.closed:
            raise ValueError("B1 requires a closed, oriented CAD")
        self.body = body
        self.cad = cad
        self.regions = _body_regions(body.template)
        self.vertex_parts, self.face_parts = _body_part_ids(body)
        self.components = _component_ids(cad)
        self.face_components = self.components[cad.faces[:, 0]]

    def signed(self, vertices):
        signed, face, closest, _ = igl.signed_distance(
            np.ascontiguousarray(vertices), self.cad.vertices, self.cad.faces,
            igl.SignedDistanceType.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
        return signed, face, closest

    def exact(self, vertices, sample, iou):
        signed, faces, _ = sample
        depths = {}
        witnesses = set()
        exact = check_meshes(vertices, self.body.faces, self.cad,
                             body_opening_edges=SMPLX_MOUTH_BOUNDARY_EDGES)
        for i in np.flatnonzero(signed < -1e-7):
            key = (int(self.vertex_parts[i]), int(self.face_components[faces[i]]))
            depths[key] = max(depths.get(key, 0.), float(-signed[i]))
        for i, k in exact["surface_pairs"]:
            witnesses.add((int(self.face_parts[i]), int(self.face_components[k])))
        for i in exact["inside_body_ids"]:
            witnesses.add((int(self.vertex_parts[i]), int(self.face_components[faces[i]])))
        for i in exact["inside_cad_ids"]:
            witnesses.add(("cad_inside_body", int(self.components[i])))
        env = Environment(max(0., -float(vertices[:, 2].min())),
                          Collision(depths, frozenset(witnesses)), iou)
        return env, exact


def _patch_horizontal(points):
    centered = points - points.mean(0)
    _, s, basis = np.linalg.svd(centered, full_matrices=False)
    return s[1] > 1e-5 and abs(basis[-1, 2]) >= .65


def _support_sites(scene, verts, joints, cfg, enabled):
    z = verts[:, 2]
    sites = []
    protected = []
    for side, region in scene.regions.items():
        heel, toe = (region[name] for name in ("heel", "forefoot"))
        low = min(z[heel].min(), z[toe].min())
        if low >= cfg["protect_foot_m"]:
            protected.append((np.r_[heel, toe], float(low)))
        station = [_take_low(ids, z, cfg["sole_station_samples"]) for ids in (heel, toe)]
        plane = [_take_low(ids, z, 24) for ids in (heel, toe)]
        if (enabled and foot_can_pull(low, [z[ids].mean() for ids in station],
                                     cfg["protect_foot_m"], cfg["support_station_max_delta_m"])
                and all(_patch_horizontal(verts[ids]) for ids in plane)):
            sites.append((np.concatenate(station), cfg["ground_margin_m"], "ground_contact"))

    cad = scene.cad
    if enabled:
        for side, hip, knee in (("left", 1, 4), ("right", 2, 5)):
            thigh = joints[knee] - joints[hip]
            if abs(thigh[2]) > cfg["seat_thigh_slope_max"] * np.linalg.norm(thigh):
                continue
            ids = scene.regions[side]["seat"]
            for name in cfg["seat_surface_ids"]:
                if name not in cad.regions:
                    continue
                hits = cad.nearest(verts[ids], name)
                upward = hits.normal[:, 2] >= .95
                aligned = upward & (np.linalg.norm(hits.closest_m[:, :2] - verts[ids, :2],
                                                    axis=1) <= .001)
                if aligned.mean() < cfg["seat_xy_coverage_fraction"]:
                    continue
                gap = verts[ids, 2] - hits.closest_m[:, 2]
                chosen = np.flatnonzero(aligned & (abs(gap) <= cfg["seat_capture_m"]))
                if len(chosen) >= cfg["seat_samples"]:
                    chosen = chosen[np.argsort(abs(gap[chosen]), kind="stable")[:cfg["seat_samples"]]]
                    sites.append((ids[chosen], hits.closest_m[chosen, 2] + cfg["ground_margin_m"], "seat_contact"))
                    break
    return sites, protected


def _collidable_samples(scene, vertices, physical, cfg):
    signed, face, closest = physical
    low = np.argsort(signed, kind="stable")[:cfg["cad_samples"]]
    ids = low[signed[low] < -1e-7]
    if len(ids):
        # The closest-point direction retains edge/corner information.
        norm = (vertices[ids] - closest[ids]) / signed[ids, None]
        return ids, norm, closest[ids]
    return ids, vertices[:0], vertices[:0]


def _clearance_safe(vertices, protected, cfg):
    lo, hi = cfg["near_window_m"]
    for ids, start in protected:
        value = vertices[ids, 2].min()
        if value < cfg["protect_foot_m"] or (lo <= start <= hi and not lo <= value <= hi):
            return False
    return True


def _mean_iou(fitter, vertices, width):
    if fitter is None:
        return None
    return float(np.mean([m["iou"] for m in fitter.metrics(vertices, width=width).values()]))


def _residual(scene, geom, joint_start, current, delta, sites, cfg, collision):
    vertices, joints = geom
    w = cfg["physical_weights"]
    terms = []
    ids, heights = ground_targets(current[:, 2], cfg["ground_margin_m"], cfg["ground_samples"])
    if len(ids):
        terms.append((vertices[ids, 2] - heights) * (w["ground"] / np.sqrt(len(ids))))
    ids, normal, nearest = collision
    if len(ids):
        signed = np.einsum("ij,ij->i", vertices[ids] - nearest, normal)
        terms.append((signed - cfg["ground_margin_m"]) * (w["cad"] / np.sqrt(len(ids))))
    terms.extend((vertices[ids, 2] - target) * (w[kind] / np.sqrt(len(ids)))
                 for ids, target, kind in sites)
    terms.extend(((joints[:22] - joint_start[:22]).ravel() * (w["joint_anchor"] / np.sqrt(22)),
                  delta[:1] * w["root_anchor"], delta[1:] * w["rotation_anchor"]))
    return np.concatenate(terms)


def _merit(vertices, signed, sites):
    # Use sums of the worst residual in each category. Contact applies only to
    # sites established from the unchanged M1 pose and valid masks.
    ground = max(0., -vertices[:, 2].min())
    penetration = max(0., -signed.min())
    contact = sum(np.mean(abs(vertices[ids, 2] - levels)) for ids, levels, _ in sites)
    return 10 * ground + 9 * penetration + 2 * contact


def _project_ground_tail(scene, chosen, initial, before, accepted, fitter, sites, protected, config):
    """Try one vertical lift, retaining the exact v1 state on rejection."""
    cfg = config["settings"]
    rule = config["projection"]
    q, t, vertices, _ = chosen
    native_up = scene.body.model_to_chair.numpy()[2]
    low = float(vertices[:, 2].min())
    lift = -low + cfg["ground_margin_m"]
    result = dict(projection_status="skipped", projection_rejected_reason=None,
                  projection_lift_mm=lift * 1000, projection_before_z_mm=low * 1000,
                  projection_final_z_mm=low * 1000, projection_trial_z_mm=None,
                  projection_trial_iou=None)

    def keep(status, reason):
        result.update(projection_status=status, projection_rejected_reason=reason)
        return chosen, accepted, result

    if lift > rule["maximum_lift_m"]:
        return keep("skipped", "projection_over_1mm")
    shift = t + (native_up * lift).astype(np.float32)
    bound = cfg["root_bound_m"]
    if abs(float((t - initial[1]) @ native_up) + lift) > bound or abs(float((shift - initial[1]) @ native_up)) > bound:
        return keep("skipped", "root_height_limit")

    with torch.inference_mode():
        mesh, joints = scene.body(torch.from_numpy(q), torch.from_numpy(shift))
    trial = mesh.numpy().astype(float)
    trial_z = float(trial[:, 2].min())
    result["projection_trial_z_mm"] = trial_z * 1000
    if trial_z < rule["minimum_post_ground_z_m"]:
        return keep("rejected", "ground_not_clear")

    near = list(protected)
    for region in scene.regions.values():
        ids = np.r_[region["heel"], region["forefoot"]]
        v1_gap = float(vertices[ids, 2].min())
        if cfg["near_window_m"][0] <= v1_gap <= cfg["near_window_m"][1]:
            near.append((ids, v1_gap))
    if not _clearance_safe(trial, near, cfg):
        return keep("rejected", "near_foot_protected")

    eps = cfg["numeric_guard_m"]
    for ids, target, kind in sites:
        surface = target - cfg["ground_margin_m"]
        maximum = rule["support_max_gap_m"][kind]
        old_gap = vertices[ids, 2] - surface
        new_gap = trial[ids, 2] - surface
        established = np.all((old_gap >= -eps) & (old_gap <= maximum))
        if established and not np.all((new_gap >= -eps) & (new_gap <= maximum)):
            return keep("rejected", "support_contact_lost")

    iou = _mean_iou(fitter, trial, cfg["iou_width"])
    result["projection_trial_iou"] = iou
    after, mesh_check = scene.exact(trial, scene.signed(trial), iou)
    reason = (accept_environment(before, after, cfg["iou_budget"], eps)
              or accept_environment(accepted, after, np.inf, eps))
    if reason or mesh_check["status"] == "uncertain":
        return keep("rejected", reason or "cad_uncertain")

    result.update(projection_status="applied", projection_final_z_mm=trial_z * 1000,
                  projection_cad_status=mesh_check["status"])
    return (q, shift, trial, joints.numpy().astype(float)), after, result



def refine(scene, q, t, fitter, config):
    """Run bounded coupled proposals. Return native float32 arrays and a receipt."""
    begin = perf_counter()
    settings = config["settings"]
    eps = settings["numeric_guard_m"]
    axes = tuple(np.asarray(settings["joint_axes"], int).T)
    q, t = np.array(q, dtype=np.float32, copy=True), np.array(t, dtype=np.float32, copy=True)
    native_up = scene.body.model_to_chair.numpy()[2]
    scale = settings["joint_scale_m_per_rad"]
    radius = np.full(1 + len(axes[0]), settings["joint_bound_rad"] * scale)
    radius[0] = settings["root_bound_m"]

    def decode(x):
        posed = q.copy()
        posed[axes] += (x[1:] / scale).astype(np.float32)
        shift = t + (native_up * x[0]).astype(np.float32)
        with torch.inference_mode():
            v, j = scene.body(torch.from_numpy(posed), torch.from_numpy(shift))
        return posed, shift, v.numpy().astype(float), j.numpy().astype(float)

    x = np.zeros_like(radius)
    initial = decode(x)
    vertices, joint_start = initial[2:]
    iou = _mean_iou(fitter, vertices, settings["iou_width"])
    sites, protected = _support_sites(scene, vertices, joint_start, settings, fitter is not None)
    init_sample = scene.signed(vertices)
    before, exact_before = scene.exact(vertices, init_sample, iou)
    start_merit = _merit(vertices, init_sample[0], sites)
    reasons = []
    proposals = []
    current = initial
    physical = init_sample
    current_merit = start_merit
    for _ in range(settings["rounds"]):
        frozen = _collidable_samples(scene, current[2], physical, settings)

        def residual(trial):
            candidate = decode(trial)
            return _residual(scene, candidate[2:], joint_start, current[2], trial, sites, settings, frozen)

        if not sites and not len(frozen[0]) and current[2][:, 2].min() >= 0:
            break
        r = residual(x)
        basis = np.eye(len(x)) * settings["fd_m"]
        jac = np.column_stack([(residual(x + d) - r) / settings["fd_m"] for d in basis])
        step = np.linalg.lstsq(jac, -r, rcond=1e-6)[0]
        improvement = None
        for fraction in settings["proposal_fractions"]:
            trial = np.clip(x + step * fraction, -radius, radius)
            state = decode(trial)
            if not _clearance_safe(state[2], protected, settings):
                reasons.append("near_foot_protected")
                continue
            sample = scene.signed(state[2])
            merit = _merit(state[2], sample[0], sites)
            if merit < current_merit - eps:
                entry = (merit, trial, state, sample)
                proposals.append(entry)
                if improvement is None or merit < improvement[0]:
                    improvement = entry
        if improvement is None:
            break
        current_merit, x, current, physical = improvement

    chosen = initial
    chosen_iou = iou
    chosen_exact = exact_before
    chosen_env = before
    decision = "fallback_m1"
    for merit, _, state, sample in sorted(proposals, key=lambda row: row[0])[:settings["exact_final_candidates"]]:
        new_iou = _mean_iou(fitter, state[2], settings["iou_width"])
        after, exact = scene.exact(state[2], sample, new_iou)
        reason = accept_environment(before, after, settings["iou_budget"], eps)
        if reason or exact["status"] == "uncertain":
            reasons.append(reason or "cad_uncertain")
            continue
        chosen, chosen_iou, chosen_exact, chosen_env, decision = state, new_iou, exact, after, "accepted"
        break
    if not proposals:
        reasons.append("no_observable_improvement")
    projection = {}
    if "projection" in config:
        projection = dict(projection_status="not_eligible", projection_rejected_reason=None,
                          projection_seconds=0.)
        if decision == "accepted" and chosen[2][:, 2].min() < 0:
            projection_begin = perf_counter()
            established, _ = _support_sites(scene, chosen[2], chosen[3], settings, fitter is not None)
            chosen, final_env, projection = _project_ground_tail(
                scene, chosen, initial, before, chosen_env, fitter, [*sites, *established], protected, config)
            projection["projection_seconds"] = perf_counter() - projection_begin
            if projection["projection_status"] == "applied":
                chosen_iou = final_env.iou
                chosen_exact = {"status": projection["projection_cad_status"]}
    return chosen[0], chosen[1], dict(
        decision=decision, reasons=reasons, proposals=len(proposals),
        selected_support=[kind for _, _, kind in sites], protected_feet=len(protected),
        iou_m1=iou, iou_b1=chosen_iou, cad_m1=exact_before["status"], cad_b1=chosen_exact["status"],
        seconds=perf_counter() - begin, **projection,
    )
