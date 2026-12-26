# Azimuth inference subset, pilot 5a0d358. No research imports.
"""Bounded upper-limb collision refinement. Consume runtime evidence only."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

import igl
import numpy as np
from scipy.spatial.transform import Rotation
import torch

def triangle_pairs_intersect(first, second, tolerance=1e-8):
    """Separating-axis test including coplanar triangle edge normals."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 3 or first.shape[1:] != (3, 3):
        raise ValueError("Expected matching N x 3 x 3 triangle arrays")
    if not len(first):
        return np.empty(0, dtype=bool)
    edges_a = np.roll(first, -1, axis=1) - first
    edges_b = np.roll(second, -1, axis=1) - second
    normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    axes = np.concatenate((normal_a[:, None], normal_b[:, None],
                           np.cross(edges_a[:, :, None], edges_b[:, None]).reshape(-1, 9, 3),
                           np.cross(edges_a, normal_a[:, None]),
                           np.cross(edges_b, normal_b[:, None])), axis=1)
    lengths = np.linalg.norm(axes, axis=-1, keepdims=True)
    axes = axes / np.maximum(lengths, 1e-15)
    projected_a = np.einsum("nvc,nac->nva", first, axes)
    projected_b = np.einsum("nvc,nac->nva", second, axes)
    overlap = ((projected_a.min(axis=1) <= projected_b.max(axis=1) + tolerance)
               & (projected_b.min(axis=1) <= projected_a.max(axis=1) + tolerance))
    return overlap.all(axis=1)


REGIONS = {
    "torso": [0, 3, 6, 9, 12, 13, 14],
    "left_upper_arm": [16], "left_forearm": [18], "left_hand": [20, *range(25, 40)],
    "right_upper_arm": [17], "right_forearm": [19], "right_hand": [21, *range(40, 55)],
    "left_thigh": [1], "left_calf": [4], "left_foot": [7, 10],
    "right_thigh": [2], "right_calf": [5], "right_foot": [8, 11],
    "head": [15, 22, 23, 24],
}


def blocked_by_cad(origin, point, triangles):
    direction = point - origin
    first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    p = np.cross(direction, second)
    area = np.einsum("ij,ij->i", first, p)
    inverse = np.divide(1., area, out=np.zeros_like(area), where=np.abs(area) > 1e-12)
    delta = origin - triangles[:, 0]
    u = np.einsum("ij,ij->i", delta, p) * inverse
    q = np.cross(delta, first)
    v = (q @ direction) * inverse
    fraction = np.einsum("ij,ij->i", second, q) * inverse
    return bool(((u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9) &
                 (fraction > 1e-6) & (fraction < 1-1e-6)).any())

def hand_frame(wrist, index, pinky):
    points = (wrist, index, pinky)
    common = sorted(set.intersection(*(set(row["support"]) for row in points)))
    if len(common) < 2 or any(row["point_m"] is None for row in points):
        return {"status": "insufficient_common_views", "common_views": common}
    w, i, p = (np.asarray(row["point_m"], dtype=float) for row in points)
    axis, span = (i+p)/2. - w, p-i
    normal = np.cross(axis, span)
    length, width = np.linalg.norm(axis), np.linalg.norm(span)
    if min(length, width) < .015 or np.linalg.norm(normal) < .15*length*width:
        return {"status": "degenerate", "common_views": common}
    return {"status": "observed", "common_views": common, "wrist_to_mcp_axis": (axis/length).tolist(),
            "unoriented_palm_plane_normal": (normal/np.linalg.norm(normal)).tolist()}

from .b1_physics import _clearance_safe, _mean_iou, _support_sites, accept_environment
def validate_native(q, t):
    if any(a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
           for a, shape in ((q, (55, 3)), (t, (3,)))):
        raise ValueError("B1 requires finite native float32 q[55,3] and t[3]")
from .cad_exact import _spatial_index, _triangle_bounds, _triangle_relation


SIDES = ("left", "right")
SELF_TARGETS = (("torso", "pelvis"), ("left_thigh",), ("right_thigh",))
SELF_SOURCES = tuple(f"{s}_{part}" for s in SIDES for part in ("forearm", "hand"))


@contextmanager
def single_thread_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def load_joint_limits(path, expected_sha256):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("B2 joint-limit file hash mismatch")
    axes = json.loads(payload)["component_limits_deg"]
    return {i: np.deg2rad([axes[str(i)][key] for key in "xyz"]) for i in range(18, 22)}


def arm_pose(q, side, axis, twist, wrist, *, compensate=False):
    """Compose local rotations while preserving the parent elbow-to-wrist vector."""
    result = q.copy()
    elbow, hand = 18+side, 20+side
    roll = Rotation.from_rotvec(axis * twist)
    if twist:
        result[elbow] = (Rotation.from_rotvec(q[elbow].astype(float)) * roll).as_rotvec()
    if compensate:
        result[hand] = (roll.inv() * Rotation.from_rotvec(q[hand].astype(float))).as_rotvec()
    elif np.any(wrist):
        result[hand] = (Rotation.from_rotvec(q[hand].astype(float))
                        * Rotation.from_rotvec(wrist)).as_rotvec()
    return result


def rotation_deltas(q, candidate, ids):
    return (Rotation.from_rotvec(q[list(ids)].astype(float)).inv()
            * Rotation.from_rotvec(candidate[list(ids)].astype(float))).magnitude()


def limit_safe(q, candidate, ids, bounds, angle_deg):
    if (rotation_deltas(q, candidate, ids) > np.deg2rad(angle_deg)+1e-7).any():
        return False
    for idx in ids:
        lo, hi = bounds[idx].T
        if (candidate[idx] < np.minimum(lo, q[idx])-1e-7).any():
            return False
        if (candidate[idx] > np.maximum(hi, q[idx])+1e-7).any():
            return False
    return True


def geometry_guard(iou_m1, iou_b1, iou, drift, budget, drift_budget):
    if drift > drift_budget:
        return "center_drift"
    if iou_m1 - iou > budget + 1e-12:
        return "iou_drop_m1"
    if iou_b1 - iou > budget + 1e-12:
        return "iou_drop_b1"
    return None


def support_guard(vertices, sites, protected, settings, max_gap):
    if not _clearance_safe(vertices, protected, settings):
        return "near_foot_window"
    for ids, levels, kind in sites:
        if np.max(abs(vertices[ids, 2]-levels)) > max_gap[kind]:
            return f"support_{kind}"
    return None


def improves(before, after, epsilon):
    return (after[0] < before[0] or after[1] < before[1] or after[2] < before[2]-epsilon)


def _inside_open_patches(points, triangles):
    # Treat an open patch as measurable only where two independent lines
    # each have an even intersection list and bracket the test point.
    votes = np.zeros(len(points), int)
    for dims in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        a, b, c = triangles[..., list(dims)].transpose(1, 0, 2)
        u, v = b-a, c-a
        det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
        use = abs(det)>1e-10
        inv = np.divide(1., det, out=np.zeros_like(det), where=use)
        pp = points[:, list(dims)]
        for start in range(0, len(pp), 48):
            sub = pp[start:start+48]
            x = sub[:, 0, None]-a[:, 0]
            y = sub[:, 1, None]-a[:, 1]
            s = (x*v[:, 1]-y*v[:, 0])*inv
            t = (u[:, 0]*y-u[:, 1]*x)*inv
            ii, jj = np.nonzero((s>=0)&(t>=0)&(s+t<=1)&use)
            z = a[jj, 2]+s[ii, jj]*u[jj, 2]+t[ii, jj]*v[jj, 2]
            for i in np.unique(ii):
                hits = np.sort(z[ii==i])
                hits = hits[np.r_[True, np.diff(hits)>1e-6]]
                if len(hits)%2:
                    continue
                k = np.searchsorted(hits, sub[i, 2])
                if k%2 and min(sub[i, 2]-hits[k-1], hits[k]-sub[i, 2])>1e-7:
                    votes[start+i] += 1
    return votes>=2


class HandBodyCollision:
    """Targeted original-triangle collision and conservative sampled depths."""

    def __init__(self, body):
        regions = {**REGIONS, "pelvis": [0], "torso": [j for j in REGIONS["torso"] if j]}
        self.faces = body.faces
        weights = body.weights.numpy()
        score = np.stack([weights[:, joints].sum(axis=1) for joints in regions.values()], axis=1)
        point_labels = score.argmax(axis=1)
        face_labels = score[self.faces].sum(axis=1).argmax(axis=1)
        self.vertex_ids = {k: np.flatnonzero((point_labels==i)&(score[:, i]>.35))
                           for i, k in enumerate(regions)}
        self.face_ids = {k: np.flatnonzero(face_labels==i) for i, k in enumerate(regions)}

    def measure(self, vertices, sources=SELF_SOURCES):
        hits = {}
        triangles = vertices[self.faces]
        for union in SELF_TARGETS:
            target = np.concatenate([self.face_ids[k] for k in union])
            if not len(target):
                continue
            geometry = triangles[target]
            low, high = geometry.min(axis=(0, 1)), geometry.max(axis=(0, 1))
            index = _spatial_index(_triangle_bounds(geometry))
            labels = {int(idx): name for name in union for idx in self.face_ids[name]}
            for source in sources:
                crossings = self._crossings(triangles, source, low, high, index, target, labels)
                points = vertices[self.vertex_ids[source]]
                points = points[np.all((points>=low)&(points<=high), axis=1)]
                depths = {}
                if len(points):
                    confirmed = points[_inside_open_patches(points, geometry)]
                    if len(confirmed):
                        sq, face, _ = igl.point_mesh_squared_distance(confirmed, vertices, self.faces[target])
                        for dist, nearest in zip(np.sqrt(np.maximum(sq, 0)), face, strict=True):
                            label = labels[target[nearest]]
                            depths[label] = max(depths.get(label, 0.), float(dist))
                for name in union:
                    if crossings[name] or depths.get(name, 0.):
                        hits[source, name] = (crossings[name], depths.get(name, 0.))
        return hits

    def _crossings(self, triangles, source, low, high, index, target, labels):
        sources = self.face_ids[source]
        bounds = _triangle_bounds(triangles[sources])
        first, second = [], []
        overlaps = np.all((bounds[:, :3]<=high)&(bounds[:, 3:]>=low), axis=1)
        for i in np.flatnonzero(overlaps):
            for j in index.intersection(bounds[i]):
                a, b = sources[i], target[j]
                if not np.any(self.faces[a, :, None] == self.faces[b, None, :]):
                    first.append(a)
                    second.append(b)
        result = Counter()
        if first:
            good = triangle_pairs_intersect(triangles[first], triangles[second])
            for i in np.flatnonzero(good):
                if _triangle_relation(triangles[first[i]], triangles[second[i]])[1]:
                    result[labels[second[i]]] += 1
        return result


@dataclass(frozen=True)
class Palm:
    ids: tuple
    normal: np.ndarray | None
    points: tuple


def _palm(views, cameras, cad, side):
    suffix = SIDES[side]
    names = [f"{suffix}_{x}" for x in ("hand_wrist", "index_mcp", "pinky_mcp")]
    ids = (20+side, 25+15*side, 31+15*side)
    if not views:
        return Palm(ids, None, ())
    raw = views["triangulation"]["points"]
    frames = {f["camera_id"]: f["points"] for f in views["observed"]}
    points, samples = [], []
    wrist_xy = f"{suffix}_body_wrist"
    other_xy = f"{SIDES[1-side]}_body_wrist"
    for name, idx in zip(names, ids, strict=True):
        row = raw[name]
        xyz = np.array(row["xyz_m"]) if row["valid"] and not row["held_out_conflict"] else None
        support = []
        if xyz is not None:
            for view in row["used_views"]:
                cam = cameras.get(view)
                if cam is None:
                    continue
                observed = frames[view]
                point = observed[name]
                wrist = observed[names[0]]
                own, other = observed[wrist_xy], observed[other_xy]
                if other["valid"] and own["valid"] and wrist["valid"]:
                    pixel = np.asarray(wrist["pixel"])
                    if np.linalg.norm(pixel-other["pixel"]) < np.linalg.norm(pixel-own["pixel"]):
                        continue
                origin = -cam.R.T @ cam.t
                if point["valid"] and not blocked_by_cad(origin, xyz, cad.triangles):
                    support.append(view)
                    samples.append((view, idx, np.asarray(point["pixel"]), float(point["raw_score"])))
        points.append(dict(point_m=xyz, support=support))
    outcome = hand_frame(*points)
    if outcome["status"] != "observed":
        return Palm(ids, None, ())
    common = set(outcome["common_views"])
    return Palm(ids, np.asarray(outcome["unoriented_palm_plane_normal"]),
                tuple(row for row in samples if row[0] in common))


def _observation_cost(joints, palm, cameras, weights):
    if palm.normal is None:
        return 0.
    residuals, confidence = [], []
    for view, idx, pixel, weight in palm.points:
        projected, z = cameras[view].project(joints[idx])
        residuals.append(min(float(np.linalg.norm(projected-pixel)), weights["observation_cap_px"])
                         if z>0 else weights["observation_cap_px"])
        confidence.append(weight)
    wrist, index, pinky = joints[list(palm.ids)]
    normal = np.cross((index+pinky)/2-wrist, pinky-index)
    agreement = abs(normal @ palm.normal) / max(np.linalg.norm(normal), 1e-12)
    return (weights["observation_m_per_px"]*np.average(residuals, weights=confidence)
            + weights["palm_plane_m"]*(1-min(1., agreement)))


def _forward(body, q, t):
    with torch.inference_mode():
        mesh, joints = body(torch.from_numpy(q), torch.from_numpy(t))
    return mesh.numpy().astype(float), joints.numpy().astype(float)


def _cad_pairs(scene, exact):
    pairs = Counter((int(scene.face_parts[i]), int(scene.face_components[k]))
                    for i, k in exact["surface_pairs"])
    return pairs


def _mesh_state(scene, self_mesh, vertices):
    signed = scene.signed(vertices)
    env, exact = scene.exact(vertices, signed, None)
    return env, exact, _cad_pairs(scene, exact), self_mesh.measure(vertices)


def _target_keys(state, side, self_limit_mm):
    env, _, pairs, hits = state
    options = (18+side, 20+side)
    cad = [(part, component) for part, component in env.collision.witnesses if part in options]
    body = [key for key, (n, depth) in hits.items() if key[0].startswith(SIDES[side])
            and (n or depth*1000>self_limit_mm)]
    return sorted(cad), sorted(body)


def _collision_receipt(state, side, self_limit_mm):
    env, _, pairs, hits = state
    cad, body = _target_keys(state, side, self_limit_mm)
    names = SIDES[side]
    cad_depth = 1000*max((d for key,d in env.collision.depths.items() if key[0] in (18+side,20+side)),
                         default=0.)
    self_depth = 1000*max((d for key,(_,d) in hits.items() if key[0].startswith(names)), default=0.)
    return dict(cad_fail=bool(cad), cad_pairs=sum(pairs[key] for key in cad),
                cad_depth_mm=cad_depth, self_fail=bool(body), self_depth_mm=self_depth,
                self_pairs=sum(hits[key][0] for key in hits if key[0].startswith(names)),
                self_regions=[dict(source=source,target=part,transverse_pairs=n,sampled_depth_mm=d*1000)
                              for (source,part),(n,d) in hits.items() if source.startswith(names)])


def _containment(scene, exact, signed_faces):
    return ({(int(scene.vertex_parts[i]), int(scene.face_components[signed_faces[i]]))
             for i in exact["inside_body_ids"]},
            {int(scene.components[i]) for i in exact["inside_cad_ids"]})


def physical_guard(scene, baseline, after, vertices_before, vertices_after, epsilon):
    reason = accept_environment(baseline[0], after[0], 0., epsilon)
    if reason:
        return reason
    if after[1]["status"]=="uncertain" and baseline[1]["status"]!="uncertain":
        return "cad_uncertain"
    if any(after[2][key]>baseline[2][key] for key in after[2] if key[0] not in range(18,22)):
        return "non_target_cad_more_pairs"
    if after[1]["inside_body_ids"] or after[1]["inside_cad_ids"]:
        old = _containment(scene, baseline[1], scene.signed(vertices_before)[1])
        new = _containment(scene, after[1], scene.signed(vertices_after)[1])
        if any(b-a for a,b in zip(old,new,strict=True)):
            return "new_cad_containment"
    for key,(n,d) in after[3].items():
        before_n,before_d = baseline[3].get(key,(0,0.))
        if n and not before_n:
            return "new_hand_body_crossing"
        if d > before_d+epsilon:
            return "hand_body_deeper"
    return None


def _severity(state, settings):
    env, _, pairs, hits = state
    cq = [item for item in env.collision.witnesses if item[0] in range(18,22)]
    self_bad = [key for key,(n,d) in hits.items() if n or d*1000>settings["self_depth_fail_mm"]]
    max_depth = max([0., *[env.collision.depths.get(key,0.) for key in cq],
                     *[d for _,d in hits.values()]])
    return (len(cq)+len(self_bad), sum(pairs[key] for key in cq)+sum(n for n,_ in hits.values()), max_depth)


def _candidate_pool(scene, self_mesh, q, t, side, palm, cameras, self_hit, bounds, settings):
    limits = settings["angle_reliable_deg"] if palm.normal is not None else settings["angle_geometry_only_deg"]
    ids = (18+side,20+side)
    axis = scene.body.joint_offsets[19+side].numpy().astype(float)
    axis /= np.linalg.norm(axis)
    samples = np.flatnonzero(np.isin(scene.vertex_parts, ids))
    rank = []
    rejected = 0
    weights = settings["clearance_ranking"]
    for f in settings["angle_fractions"]:
        for mode in settings["modes"]:
            for sign in settings["order_signs"]:
                angle = sign*np.deg2rad(limits*f)
                delta = np.zeros(3)
                is_wrist = mode.startswith("wrist_")
                if is_wrist:
                    delta["xyz".index(mode[-1])] = angle
                qp = arm_pose(q, side, axis, 0. if is_wrist else angle, delta,
                              compensate=mode=="compensated_twist")
                if not limit_safe(q, qp, ids, bounds, limits):
                    rejected += 1
                    continue
                v,j = _forward(scene.body, qp, t)
                signed = scene.signed(v[samples])[0]
                d = max(0., -float(signed.min()))
                n = np.count_nonzero(signed < -1e-7)
                self_values = self_mesh.measure(v, SELF_SOURCES[2*side:2*side+2]).values() if self_hit else ()
                planes = _observation_cost(j, palm, cameras, weights)
                n += sum(x for x,_ in self_values)
                d = max((d, *[how for _,how in self_values]))
                key = (d+n*weights["physical_count_m"]+planes+
                       weights["rotation_m_per_rad"]*sum(rotation_deltas(q,qp,ids)))
                rank.append((float(key), qp))
    assert len(rank)+rejected == settings["proposals_per_trigger_side"]
    return sorted(rank, key=lambda x:x[0]), rejected


def refine(scene, self_mesh, q, t, m1_q, m1_t, fitter, views, cameras, limits,
           settings, b1_policy, limits_sha256):
    """Return native q/t and diagnostic receipt, falling back by identity."""
    start = perf_counter()
    validate_native(q,t)
    validate_native(m1_q,m1_t)
    v, j = _forward(scene.body,q,t)
    before = _mesh_state(scene,self_mesh,v)
    self_limit = settings.get("self_depth_fail_mm",2.)
    seen = {}
    rows = {}
    for i, name in enumerate(SIDES):
        palm = _palm(views,cameras,scene.cad,i)
        seen[i] = palm
        old = _collision_receipt(before,i,self_limit)
        rows[name] = dict(palm_obs_valid=palm.normal is not None, angle_limit_deg=(
            settings.get("angle_reliable_deg",30) if palm.normal is not None else
            settings.get("angle_geometry_only_deg",10)), angle_limit_hit=False, baseline=old, result=old,
            triggered=old["cad_fail"] or old["self_fail"], angle_limit_rejections=0,
            b2_applied=False, b2_fallback_reason="no_target_collision", center_drift_mm=0.)
    triggered = [i for i,n in enumerate(SIDES) if rows[n]["triggered"]]
    iou_ref, iou_base = None, None
    rejects = Counter()
    candidates = []
    support_before, protected = [], []
    if triggered and fitter is not None:
        width = settings["iou_width"]
        iou_base = _mean_iou(fitter,v,width)
        equivalent = np.array_equal(q,m1_q) and np.array_equal(t,m1_t)
        iou_ref = iou_base if equivalent else _mean_iou(fitter,_forward(scene.body,m1_q,m1_t)[0],width)
        b1_settings = b1_policy["settings"]
        gaps = b1_policy["projection"]["support_max_gap_m"]
        sites, protected = _support_sites(scene,v,j,b1_settings,True)
        support_before = [site for site in sites if
                          np.max(abs(v[site[0],2]-site[1]))<=gaps[site[2]]]
        ranks = {}
        for i in triggered:
            row = rows[SIDES[i]]
            ranked, n = _candidate_pool(scene,self_mesh,q,t,i,seen[i],cameras,row["baseline"]["self_fail"],limits,settings)
            row["angle_limit_rejections"] = n
            ranks[i] = ranked
        viable = [i for i in triggered if ranks[i]]
        if len(viable)==2:
            both = q.copy()
            for i in viable:
                changed = [18+i,20+i]
                both[changed] = ranks[i][0][1][changed]
            best = min(viable,key=lambda i:ranks[i][0][0])
            candidates = [(both,tuple(viable)),(ranks[best][0][1],(best,))]
        elif viable:
            i = viable[0]
            candidates = [(pose,(i,)) for _,pose in ranks[i][:settings["exact_candidates_per_pose"]]]
    epsilon = settings.get("mesh_epsilon_m",5e-6)
    base_cost = _severity(before, settings) if candidates else None
    out, iou_final, drift = q, iou_base, 0.
    for candidate, changed_sides in candidates:
        vv,jj = _forward(scene.body,candidate,t)
        after = _mesh_state(scene,self_mesh,vv)
        reason = physical_guard(scene,before,after,v,vv,epsilon)
        reason = reason or support_guard(vv,support_before,protected,b1_settings,gaps)
        if not reason and not improves(base_cost,_severity(after,settings),epsilon):
            reason = "no_physical_gain"
        if not reason:
            cand_iou = _mean_iou(fitter,vv,width)
            candidate_drift = np.linalg.norm(jj[18:22]-j[18:22],axis=1)
            reason = geometry_guard(iou_ref,iou_base,cand_iou,float(candidate_drift.max()),
                                    settings["iou_budget"],settings["center_budget_m"])
        if reason:
            rejects[reason] += 1
            continue
        out, iou_final, drift = candidate, cand_iou, float(candidate_drift.max())*1000
        for i,n in enumerate(SIDES):
            rows[n]["result"] = _collision_receipt(after,i,self_limit)
            rows[n]["center_drift_mm"] = float(candidate_drift[[i,2+i]].max())*1000
            if i in changed_sides:
                rows[n]["b2_applied"] = True
                rows[n]["b2_fallback_reason"] = None
                rows[n]["angle_limit_hit"] = bool(np.isclose(
                    np.rad2deg(rotation_deltas(q,candidate,(18+i,20+i))),rows[n]["angle_limit_deg"],atol=.0001).any())
        break
    reason = (None if out is not q else "no_target_collision" if not triggered else
              "no_valid_masks" if fitter is None else
              next(iter(rejects), "no_joint_limit_safe_candidate"))
    for i in triggered:
        row = rows[SIDES[i]]
        if not row["b2_applied"]:
            row["b2_fallback_reason"] = reason or "side_not_selected"
    for row in rows.values():
        row.update(iou_delta_m1=None if iou_ref is None else iou_final-iou_ref,
                   iou_delta_b1=0. if out is q else iou_final-iou_base)
    validate_native(out,t)
    return out,t,dict(b2_applied=out is not q,b2_fallback_reason=reason,sides=rows,
                      iou_m1=iou_ref,iou_b1=iou_base,iou_b2=iou_final,
                      center_drift_mm=drift, exact_candidates_evaluated=sum(rejects.values())+(out is not q),
                      candidate_rejections=dict(rejects), joint_limits_sha256=limits_sha256,
                      seconds=perf_counter()-start)
