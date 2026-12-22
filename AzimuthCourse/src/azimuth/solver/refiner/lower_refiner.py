"""Contact-constrained lower-body correction for a frozen Unified v1 mesh."""

from time import perf_counter

import numpy as np
import torch

from azimuth.core.collision import TRIANGLE_TOLERANCE_M, triangle_box_hits
from azimuth.prediction.unified import seat_gap


SIDES = ("left", "right")
LEGS = ((1, 4, 7), (2, 5, 8))
LOCKED = sorted(set(range(55)).difference(*LEGS))
PLANT_LOW_M, PLANT_HIGH_M = 0.0003, 0.0015
PLANT_GOAL_M = 0.0008
SEAT_LOW_M, SEAT_HIGH_M = 0.001, 0.002
LIFT_GAP_M = 0.015
SYNTH_CONTACT_M = 0.008
FLOATING_M = 0.020
ROOT_LIMIT_M = 0.100


def _seat_support(asset, q, count):
    seat = asset["seat_contact"]
    values = [asset["floor_z"], seat["z"], *seat["x"], *seat["y"]]
    return q.new_tensor(values).expand(count, -1)


def _support_minima(geometry, asset, surface):
    n = len(surface)
    support = _seat_support(asset, surface, n)
    floors = geometry.sole_minima(surface, support[:, 0]).reshape(n, 2, 2)
    seat, valid = seat_gap(surface.index_select(1, geometry.seat), support)
    return floors, seat, valid


def _stations(geometry, surface):
    stations = []
    for side in SIDES:
        for patch in ("heel", "forefoot"):
            vertices = surface.index_select(1, getattr(geometry, f"{side}_{patch}"))
            ids = vertices[..., 2].topk(6, largest=False).indices
            stations.append(vertices.gather(1, ids.unsqueeze(-1).expand(-1, -1, 3)).mean(1))
    return torch.stack(stations, dim=1).reshape(len(surface), 2, 2, 3)


def _lower_collisions(body, vertices, asset):
    faces = np.asarray(body.faces)
    weights = body.weights.detach().cpu().numpy()
    belongs = weights.argmax(1)
    lower = np.isin(belongs, [0, 1, 2, 4, 5, 7, 8, 10, 11])
    triangles = vertices.detach().cpu().numpy()[faces[lower[faces].any(axis=1)]]
    minimum, maximum = triangles.min(axis=1), triangles.max(axis=1)
    collisions = {}
    for box in asset["collision_boxes"]:
        low = np.asarray(box["min"],dtype=float) + TRIANGLE_TOLERANCE_M
        high = np.asarray(box["max"],dtype=float) - TRIANGLE_TOLERANCE_M
        overlap = ((minimum <= high) & (maximum >= low)).all(axis=1)
        hits = triangle_box_hits(triangles[overlap],box["min"],box["max"])
        if hits:
            collisions[box["name"]] = hits
    return collisions


def _measure(body, pose, translation, geometry, asset, *, vertices=None):
    skin = geometry(pose[None], translation[None])
    floor, seat, valid = _support_minima(geometry, asset, skin)
    full = body(pose, translation)[0] if vertices is None else vertices
    world_floor = full[..., 2].min() - float(asset["floor_z"])
    stations = _stations(geometry, skin)[0]
    return floor[0], seat[0], bool(valid[0]), float(world_floor), stations, full


def _summary(measured):
    floors, seat, valid, world_floor, stations, _ = measured
    return {"foot_region_gap_mm": (floors * 1000).tolist(),
            "foot_min_mm": (floors.amin(1) * 1000).tolist(),
            "seat_min_mm": float(seat * 1000) if valid else None,
            "full_mesh_floor_min_mm": world_floor * 1000,
            "foot_station_xy_m": stations[..., :2].tolist()}


def _intent(gaps, evidence, asset, probabilities):
    """Separate absolute floor bias from a lift supported by both pose and observations."""
    points = evidence.get("foot_xyz_m")
    valid = evidence.get("foot_valid")
    confidence = evidence.get("foot_confidence")
    enough = torch.zeros(2, dtype=torch.bool, device=gaps.device)
    relative = torch.zeros_like(gaps)
    if points is not None and valid is not None:
        masked = valid.reshape(2, 2).bool() & torch.isfinite(points.reshape(2, 2, 3)).all(-1)
        if confidence is not None:
            masked &= confidence.reshape(2, 2) >= 0.2
        enough = masked.any(dim=1)
        heights = points.reshape(2, 2, 3)[..., 2] - float(asset["floor_z"])
        relative = heights.masked_fill(~masked, float("inf")).amin(dim=1)
        relative = torch.where(enough, relative, torch.zeros_like(relative))
    signed_gap = gaps - gaps.flip(0)
    relative_gap = relative - relative.flip(0)
    # A clear positive unilateral pose is protected on a visible planted base.
    # When both float, require actual unilateral difference in both sources.
    supported = (gaps.flip(0) < 0.012) | (enough.all() & (relative_gap >= 0.008))
    lift = (signed_gap >= LIFT_GAP_M - 0.0005) & (gaps >= LIFT_GAP_M) & supported
    # Treat near-boundary elevated observations as deliberate until a direct
    # plantar proxy or the network's already-trained planted head agrees.
    confident_ground = enough & (relative <= 0.006)
    if probabilities is not None:
        confident_ground |= probabilities >= 0.75
    return lift, confident_ground, enough, relative


def _small(body, decoder, geometry, pose, translation, measured, asset, lift, confident,
           *, edge_active):
    floor, _, valid, _, original, _ = measured
    gaps = floor.amin(dim=1)
    buried = (-0.003 <= gaps) & (gaps < -0.0001)
    fringe = (SYNTH_CONTACT_M < gaps) & (gaps <= 0.010) & confident
    use = (buried | (fringe if edge_active else False)) & ~lift
    if not bool(use.any()):
        return None
    goals = torch.where(use, torch.full_like(gaps,PLANT_GOAL_M), gaps)
    knee, ankle, frame = decoder.targets(pose[None], translation[None])
    original_ankle = ankle.clone()
    columns = [index for i, leg in enumerate(LEGS) if bool(use[i]) for index in leg]
    for _ in range(3):
        ankle[..., 2] += (goals - gaps)
        solved, reachable = decoder(pose[None], translation[None], ankle, frame, knee_hint=knee)
        if not bool(reachable[0, use].all()):
            return None
        candidate = pose.clone()
        candidate[columns] = solved[0, columns]
        sampled = geometry(candidate[None], translation[None])
        gaps = _support_minima(geometry, asset, sampled)[0][0].amin(dim=1)
    new = _measure(body,candidate,translation,geometry,asset)
    new_floor, new_seat, has_seat, whole_floor, new_stations, new_vertices = new
    lower_before = _lower_collisions(body, measured[-1], asset)
    lower_after = _lower_collisions(body, new_vertices, asset)
    xy_mm = ((new_stations[..., :2] - original[..., :2]).norm(dim=-1) * 1000)
    final_gaps = new_floor.amin(1)
    supported = ((final_gaps[use] >= PLANT_LOW_M) & (final_gaps[use] <= PLANT_HIGH_M)).all()
    retained = ((final_gaps[~use] - floor.amin(1)[~use]).abs() <= 0.0004).all()
    if not bool(supported & retained):
        return None
    if (float(xy_mm.max()) > 2.5 or whole_floor < min(-0.0001, measured[3]) - 1.e-6
            or any(n > lower_before.get(box, 0) for box, n in lower_after.items())
            or (valid and (not has_seat or (-0.0001 <= measured[1] <= 0.005
                                           and not (-0.0001 <= new_seat <= 0.005))))):
        return None
    return candidate, translation, {"changed_sides": [s for i,s in enumerate(SIDES) if bool(use[i])],
        "ankle_z_delta_mm": ((ankle - original_ankle)[0, :, 2] * 1000).tolist(),
        "station_xy_shift_mm": xy_mm.tolist(), "lower_cad_hits_before": lower_before,
        "lower_cad_hits_after": lower_after, "root_z_delta_mm": 0.}


def _large_trial(decoder, geometry, pose, translation, asset, roots, wanted, ankle, frame, goal_z):
    n = len(roots)
    seq = pose.expand(n, -1, -1)
    trans = translation + roots[:,None] * decoder.to_chair[2]
    local = ankle.expand(n, -1, -1).clone()
    frame = frame.expand(n, -1, -1, -1)
    for i in range(4):
        solved, reachable = decoder(seq, trans, local, frame)
        surface = geometry(solved, trans)
        floor, seat, valid = _support_minima(geometry, asset, surface)
        stations = _stations(geometry, surface)
        minima = floor.amin(dim=2)
        if i < 3:
            correction = wanted[None] - stations.mean(dim=2)
            correction[..., 2] = goal_z - minima
            local += correction
    return solved, trans, reachable, seat, valid, minima, stations


def _large(model, decoder, geometry, pose, translation, measured, asset, lift, diag, max_root_m,
           *, preserve_ankle_frame=False, timings=None):
    body = model.body
    initial_gaps = measured[0].amin(dim=1)
    target_data = diag.get("target", {}).get("stations")
    _, origin, origin_frame = decoder.targets(pose[None], translation[None])
    # The same foot-station XY entering Unified v1 is the centre observation.
    # A retained raised foot keeps its previous station world yaw and pitch.
    visual_stations = measured[4].clone() if target_data is None else target_data[0].reshape(2,2,3).clone()
    if not bool(torch.isfinite(visual_stations).all()):
        return None
    visual_stations[~lift, :, 2] = float(asset["floor_z"]) + 0.002
    target_center = visual_stations.mean(dim=1)
    floor = pose.new_tensor([asset["floor_z"]])
    if preserve_ankle_frame:
        ankle, frame = origin, origin_frame
    else:
        ankle, frame = model.regress.backbone.transfer(visual_stations[None], floor)
        ankle[:, lift] = origin[:, lift]
        frame[:, lift] = origin_frame[:, lift]
    target_z = torch.where(lift, initial_gaps, torch.full_like(initial_gaps,PLANT_GOAL_M))

    milliseconds = timings if timings is not None else {}
    coarse_begin = perf_counter()
    coarse = pose.new_tensor(np.linspace(-max_root_m,max_root_m,25))
    first = _large_trial(decoder,geometry,pose,translation,asset,coarse,target_center,ankle,frame,target_z)
    def rank(values, nodes):
        _, _, reachable, seat, valid, minimum, stations = values
        planted_violation = ((PLANT_LOW_M - minimum).relu() + (minimum - PLANT_HIGH_M).relu())
        lifted_violation = ((minimum - initial_gaps).abs() - 0.002).relu()
        foot_violation = torch.where(lift,lifted_violation,planted_violation).amax(dim=1)
        seat_violation = (SEAT_LOW_M - seat).relu() + (seat - SEAT_HIGH_M).relu()
        xy = (stations.mean(dim=2)[..., :2] - target_center[None, :, :2]).norm(dim=-1).amax(dim=1)
        key = [(not ok, round(gap,6), round(drift,6), abs(node)) for ok,gap,drift,node in zip(
            (valid & reachable.all(dim=1)).tolist(), torch.maximum(foot_violation,seat_violation).tolist(),
            xy.tolist(), nodes.tolist(), strict=True)]
        return sorted(range(len(nodes)), key=key.__getitem__)

    milliseconds["coarse_ms"] = (perf_counter() - coarse_begin) * 1000.
    local_begin = perf_counter()
    around = torch.cat([coarse[i] + pose.new_tensor(np.arange(-9,10) * .001)
                        for i in rank(first,coarse)[:3]])
    local = around.clamp(-max_root_m,max_root_m).unique(sorted=True)
    local = local[~torch.isin(local,coarse)]
    extra = (_large_trial(decoder,geometry,pose,translation,asset,local,target_center,ankle,frame,target_z)
             if local.numel() else tuple(values[:0] for values in first))
    roots, ordering = torch.cat([coarse,local]).sort()
    estimates = tuple(torch.cat([a,b],dim=0)[ordering] for a,b in zip(first,extra,strict=True))
    milliseconds["local_ms"] = (perf_counter() - local_begin) * 1000.
    exact_begin = perf_counter()
    poses, translations, reachable, seats, valid, minima, stations = estimates
    for i in rank(estimates,roots):
        support = bool(((minima[i, ~lift] >= PLANT_LOW_M) & (minima[i, ~lift] <= PLANT_HIGH_M)).all())
        raises = bool(((minima[i, lift] - initial_gaps[lift]).abs() <= 0.002).all())
        if not bool(valid[i] & reachable[i].all()) or not support or not raises:
            continue
        if not bool(-0.0001 <= seats[i] <= 0.005):
            continue
        candidate, trans = poses[i], translations[i]
        checked = _measure(body, candidate, trans, geometry, asset)
        lower_hits = _lower_collisions(body, checked[-1], asset)
        xy_error = (stations[i].mean(dim=1)[..., :2] - target_center[..., :2]).norm(dim=-1) * 1000
        if not lower_hits and checked[3] >= -0.0001 and float(xy_error.max()) <= 8.:
            milliseconds["exact_ms"] = (perf_counter() - exact_begin) * 1000.
            return candidate, trans, dict(root_z_delta_mm=float(roots[i] * 1000),
                station_midpoint_xy_residual_mm=xy_error.tolist(), lower_cad_hits_after=lower_hits,
                seat_nominal_target_mm=[SEAT_LOW_M * 1000,SEAT_HIGH_M * 1000],
                seat_target_hit=bool(SEAT_LOW_M <= checked[1] <= SEAT_HIGH_M),
                root_candidates=len(roots), kept_lifted_foot=list(bool(x) for x in lift))
    milliseconds["exact_ms"] = (perf_counter() - exact_begin) * 1000.
    return None


def _compound(model, decoder, geometry, pose, translation, measured, asset, lift, timings):
    floors, seat, valid, _, stations, vertices = measured
    gaps = floors.amin(dim=1)
    buried = (-0.003 <= gaps) & (gaps < -0.0001)
    # This branch must repair both local violations in one result. An already
    # physically valid seat or a deeper failure stays on the existing path.
    seat_fails = valid and -0.002 <= seat < -0.0001
    if not (seat_fails and bool((buried & ~lift).any())):
        return None
    movement = {"target": {"stations": stations.reshape(1,4,3)}}
    improved = _large(model,decoder,geometry,pose,translation,measured,asset,lift,movement,0.002,
                      preserve_ankle_frame=True,timings=timings)
    if improved is None:
        return None
    q,t,details = improved
    after = _measure(model.body,q,t,geometry,asset)
    shifted_mm = (after[4][..., :2] - stations[..., :2]).norm(dim=-1) * 1000.
    change_on_lift = (after[0].amin(dim=1)[lift] - gaps[lift]).abs()
    if float(shifted_mm.max()) > 2.5 or bool((change_on_lift > 0.0004).any()):
        return None
    details["station_xy_shift_mm"] = shifted_mm.tolist()
    details["lower_cad_hits_before"] = _lower_collisions(model.body,vertices,asset)
    details["changed_sides"] = [side for side in SIDES]
    return q,t,details


@torch.inference_mode()
def refine_lower(model, result, asset, evidence, *, allow_large=True):
    """Return a refined 55-joint pose, native translation, and CAD diagnostics."""
    pose, trans = result["pose"], result["translation"]
    body = model.body
    geometry = model.regress.backbone.regions
    decoder = model.regress.backbone.decoder
    measured_since = perf_counter()
    prior = _measure(body,pose,trans,geometry,asset,vertices=result.get("vertices"))
    timings = {"initial_measurement_ms": (perf_counter() - measured_since) * 1000.}
    gaps = prior[0].amin(dim=1)
    diag = result.get("trace",{}).get("diagnostic",{})
    probs = diag.get("plantar", {}).get("planted_probability")
    lift, confident, enough, vis_heights = _intent(gaps,evidence,asset,None if probs is None else probs[0])
    seat_correction = diag.get("seat_feedback",{}).get("root_delta_m")
    saturated = seat_correction is not None and float(seat_correction[0]) >= 0.0099
    seat_penetrated = prior[2] and float(prior[1]) < -0.0001
    bilateral_float = bool((gaps > FLOATING_M).all() & ~lift.any())
    seat_or_float = bool(seat_penetrated and saturated or bilateral_float)
    large_trigger = allow_large and prior[2] and seat_or_float and bool(enough.all())
    trace = dict(mode="unchanged", before=_summary(prior), after=_summary(prior),
        protecting_lift=lift.tolist(), confident_ground=confident.tolist(),
        visual_station_min_gap_mm=(vis_heights * 1000).tolist(), seat_feedback_saturated=saturated,
        timing=timings,
        large_trigger=large_trigger, large_reason=dict(saturated_seat=bool(seat_penetrated and saturated),
            bilateral_float_no_lift=bilateral_float))
    candidate = _large(model,decoder,geometry,pose,trans,prior,asset,lift,diag,ROOT_LIMIT_M,
                       timings=timings) if large_trigger else None
    mode = "seated_root_and_legs"
    if candidate is None and not large_trigger:
        compound_ms = {}
        candidate = _compound(model,decoder,geometry,pose,trans,prior,asset,lift,compound_ms)
        if compound_ms:
            timings["compound"] = compound_ms
        mode = "small_seat_plantar"
    if candidate is None:
        candidate = _small(body,decoder,geometry,pose,trans,prior,asset,lift,confident,edge_active=True)
        mode = "small_plantar"
    if candidate is None:
        if large_trigger:
            trace["reject_reason"] = "no bounded root + leg candidate passed floor, seat and lower CAD"
        return pose, trans, trace
    q, t, details = candidate
    assert torch.equal(q[LOCKED],pose[LOCKED])
    assert torch.equal(t[[0,2]],trans[[0,2]])
    trace.update(mode=mode, after=_summary(_measure(body,q,t,geometry,asset)), **details)
    return q, t, trace


@torch.inference_mode()
def recheck_lower(model, pose, translation, asset, evidence, lower_trace, *, max_root_mm=1.):
    """Check the final skinned floor and seat after upper pose-blend changes."""
    geometry = model.regress.backbone.regions
    decoder = model.regress.backbone.decoder
    body = model.body
    prior = _measure(body,pose,translation,geometry,asset)
    lift = torch.as_tensor(lower_trace.get("protecting_lift",[False,False]), device=pose.device)
    confident = torch.as_tensor(lower_trace.get("confident_ground",[False,False]), device=pose.device)
    candidate = _small(body,decoder,geometry,pose,translation,prior,asset,lift,confident,edge_active=False)
    if candidate is None and lower_trace.get("mode") == "seated_root_and_legs" and prior[2]:
        collisions = _lower_collisions(body,prior[-1],asset)
        unacceptable = float(prior[1]) < -0.0001 or bool(collisions) or prior[3] < -0.0001
        if unacceptable and max_root_mm > 0:
            # Last pass uses the just-solved physical station centres, never the
            # original floating station heights. Root X/Y stay frozen.
            diag = {"target": {"stations": prior[4].reshape(1,4,3)}}
            candidate = _large(model,decoder,geometry,pose,translation,prior,asset,lift,diag,
                               min(1.,max_root_mm) * 0.001, preserve_ankle_frame=True)
    if candidate is None:
        return pose, translation, dict(mode="unchanged",before=_summary(prior),after=_summary(prior))
    q,t,details = candidate
    assert torch.equal(q[LOCKED],pose[LOCKED]) and torch.equal(t[[0,2]],translation[[0,2]])
    return q, t, dict(mode="lower_final_recheck", before=_summary(prior),
                      after=_summary(_measure(body,q,t,geometry,asset)),**details)
