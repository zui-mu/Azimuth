"""Inference-only hand support and arm collision refinement using bounded SMPL-X IK."""
from itertools import product
import math
from time import perf_counter

import numpy as np
import torch

from azimuth.core.collision import assess_mesh, triangle_box_hits
from azimuth.prediction.unified import BodySubset, axis_angle_to_matrix, box_sdf, pair_xy

from . import contact_geometry

SIDES = ("left", "right")
STATE_NAMES = ("rail", "thigh", "free")
ARM = ((16, 18, 20), (17, 19, 21))
PATCHES = ("heel", "radial", "ulnar")
BOUNDS = {
    False: dict(angles_deg=15., wrist_mm=15., swivel_deg=22.),
    True: dict(angles_deg=55., wrist_mm=125., swivel_deg=56.),
}


def _hits(vertices, left, right, sat):
    """Use the exact region-pair SAT predicate with shared-vertex exclusion."""
    a, b = vertices[left], vertices[right]
    if not len(a) or not len(b):
        return 0
    lo_a, hi_a = a.min(axis=1), a.max(axis=1)
    lo_b, hi_b = b.min(axis=1), b.max(axis=1)
    hit_b = ((hi_b >= lo_a.min(axis=0)) & (lo_b <= hi_a.max(axis=0))).all(axis=1)
    if not hit_b.any():
        return 0
    b, lo_b, hi_b, right = b[hit_b], lo_b[hit_b], hi_b[hit_b], right[hit_b]
    hit_a = ((hi_a >= lo_b.min(axis=0)) & (lo_a <= hi_b.max(axis=0))).all(axis=1)
    a, lo_a, hi_a, left = a[hit_a], lo_a[hit_a], hi_a[hit_a], left[hit_a]
    overlap = np.ones((len(a), len(b)), dtype=bool)
    for axis in range(3):
        overlap &= (lo_a[:, None, axis] <= hi_b[None, :, axis] + 1e-8)
        overlap &= (lo_b[None, :, axis] <= hi_a[:, None, axis] + 1e-8)
    i, j = np.nonzero(overlap)
    disjoint = ~(left[i, :, None] == right[j, None, :]).any(axis=(1, 2))
    return int(sat.triangle_pairs_intersect(a[i[disjoint]], b[j[disjoint]]).sum())


def _rails(vertices, asset, regions):
    result = {}
    for i, side in enumerate(SIDES):
        top = asset["armrests"][side]
        patches = np.array([vertices[regions[side][k]].mean(axis=0) for k in PATCHES])
        low = np.array([top["x"][0], top["y"][0]])
        high = np.array([top["x"][1], top["y"][1]])
        covered = ((low <= patches[:, :2]) & (patches[:, :2] <= high)).all(axis=-1)
        gap = (patches[:, 2] - top["z"]) * 1000
        normal = np.cross(patches[1] - patches[0], patches[2] - patches[0])
        down = float(normal[2] * (1 - 2 * i) / max(np.linalg.norm(normal), 1e-12))
        near = int((covered & (-.1 <= gap) & (gap <= 10)).sum())
        result[side] = dict(contact=near >= 2 and down > .5, regions_near=near,
                            covered=covered.tolist(), gaps_mm=gap.tolist(), normal_down=down)
    return result


def _valid_lower(geometry):
    seats = [gap for gap in geometry["seat_gap_mm"].values() if gap is not None]
    return bool(seats and -.1 <= min(seats) <= 5 and geometry["ground_penetration_mm"] <= .1)


class Geometry:
    def __init__(self, model):
        self.model = model
        body = self.body = model.body
        self.sat = contact_geometry
        self.measure = contact_geometry.HandGeometry(body.faces, body.weights.numpy(), model.regions)
        weights, faces = body.weights.numpy(), body.faces
        names = list(self.sat.REGIONS)
        weight = np.stack([weights[:, indices].sum(axis=1) for indices in self.sat.REGIONS.values()], axis=1)
        winner = weight[faces].mean(axis=1).argmax(axis=1)
        self.regions = {name: faces[winner == i] for i, name in enumerate(names)}
        self.checked_pairs = sorted(self.sat.checked_region_pairs())
        self.arm_groups = [
            {side + "_upper_arm", side + "_forearm", side + "_hand"} for side in SIDES
        ]
        self.arm_faces = [np.concatenate([self.regions[k] for k in sorted(group)]) for group in self.arm_groups]
        self.skin = {}
        self.nomination_basis = [
            [torch.as_tensor(model.regions[side][key], dtype=torch.long) for key in PATCHES]
            for side in SIDES
        ]

    def hip_free(self, vertices, i):
        intersections = {}
        for left, right in self.checked_pairs:
            if not self.arm_groups[i].intersection((left, right)):
                continue
            hit = _hits(vertices, self.regions[left], self.regions[right], self.sat)
            if hit:
                intersections[f"{left}/{right}"] = hit
        return intersections

    def hand_stats(self, vertices, asset, route, sides=(0, 1)):
        armrests = _rails(vertices, asset, self.model.regions)
        hands = self.measure.score(vertices, asset, armrests)
        result = {}
        for i in sides:
            side = SIDES[i]
            stats = hands[side]
            gaps = [p["thigh_gap_mm"] for p in stats["patches"].values()]
            thigh_patches = sum(x is not None and 0 <= x <= 10 for x in gaps)
            rail = armrests[side]
            groups = self.arm_groups[i]
            hand_faces = vertices[self.regions[side + "_hand"]]
            forearm = vertices[self.regions[side + "_forearm"]]
            arm = vertices[self.arm_faces[i]]
            any_cad = {
                box["name"]: count for box in asset["collision_boxes"]
                if (count := triangle_box_hits(arm, box["min"], box["max"]))
            }
            rail_boxes = [box for box in asset["collision_boxes"] if "armrest" in box["name"]]
            rail_fingers = sum(triangle_box_hits(hand_faces, box["min"], box["max"]) for box in rail_boxes)
            rail_arm = sum(triangle_box_hits(forearm, box["min"], box["max"]) for box in rail_boxes)
            body = self.hip_free(vertices, i)
            state = STATE_NAMES[route[i]]
            contact = {
                "rail": rail["contact"],
                "thigh": thigh_patches >= 2 and stats["thigh"] and stats["self_clear"],
                "free": stats["free"],
            }[state]
            if state == "rail":
                residuals = [max(-.1 - h, 0., h - 10.) if ok else 30.
                             for h, ok in zip(rail["gaps_mm"], rail["covered"], strict=True)]
            elif state == "thigh":
                residuals = [30. if h is None else max(-h, 0., h - 10.) for h in gaps]
            else:
                residuals = [0., 0.]
            result[side] = dict(
                state=state, contact=bool(contact), all_clear=bool(not any_cad and not body and stats["self_clear"]),
                contact_legacy=bool(stats[state]) and bool(stats["self_clear"]),
                thigh_patches=thigh_patches, thigh_gap_mm=gaps, rail=rail,
                hand_thigh_penetration_mm=stats["max_vertical_inside_mm"],
                furniture_triangle_counts=any_cad, rail_hand_triangles=rail_fingers,
                rail_forearm_triangles=rail_arm, self_triangle_pairs=body,
                contact_residual_mm=float(sorted(residuals)[1]),
            )
        return result

    def profile(self, q, t, asset, route, *, vertices=None, joints=None):
        if vertices is None:
            surface, joints = self.body(q, t)
        else:
            surface = vertices
            if joints is None:
                _, joints = self.body(q, t, mesh=False)
        xyz = surface.numpy()
        physical = assess_mesh(xyz, self.body.faces, asset, self.body.template)
        hands = self.hand_stats(xyz, asset, route)
        active = [values for values in hands.values() if values["state"] != "free"]
        missing = sum(not x["contact"] for x in active)
        collisions = sum(sum(x["furniture_triangle_counts"].values()) for x in active)
        self_pairs = {}
        for row in hands.values():
            self_pairs.update(row["self_triangle_pairs"])
        return dict(
            hands=hands, physics=physical, physical_lower=_valid_lower(physical),
            all_contacts_clear=all(row["contact"] and row["all_clear"] for row in hands.values()),
            deficit=(missing, collisions, sum(self_pairs.values()),
                     float(sum(x["contact_residual_mm"] for x in active))),
        ), surface, joints

    def get_skin(self, i):
        if i not in self.skin:
            armfaces = torch.as_tensor(self.arm_faces[i], dtype=torch.long)
            faceids = armfaces.flatten()
            hands = torch.as_tensor(self.measure.hand[SIDES[i]])
            patches = self.nomination_basis[i]
            flat = torch.cat((faceids, hands, *patches)).unique(sorted=True)
            subset = BodySubset(self.body, flat)
            forearms = torch.as_tensor(self.regions[SIDES[i] + "_forearm"], dtype=torch.long)
            sensors = forearms.flatten().unique()[::9].contiguous()
            self.skin[i] = (subset, torch.searchsorted(flat, armfaces), torch.searchsorted(flat, sensors),
                            torch.searchsorted(flat, hands),
                            [torch.searchsorted(flat, part) for part in patches])
        return self.skin[i]


def _geometry(model):
    # One run owns each body instance. Store a plain cache on that instance and
    # rebuild it if the coordinator installs a new SMPL-X shape.
    geometry = getattr(model, "_post_refine_geometry", None)
    if geometry is None or geometry.body is not model.body:
        geometry = Geometry(model)
        object.__setattr__(model, "_post_refine_geometry", geometry)
    return geometry


@torch.inference_mode()
def upper_quality(model, pose, translation, asset, route, *, vertices=None):
    """Exact inference-only quality for before/after or alternative start selection."""
    if "armrests" not in asset or not all(side in asset["armrests"] for side in SIDES):
        return dict(hands={}, physics={}, physical_lower=True, all_contacts_clear=True, deficit=(0,0,0,0.))
    return _geometry(model).profile(pose, translation, asset, route, vertices=vertices)[0]


def _patch_centers(vertices, groups):
    return torch.stack([vertices[..., group, :].mean(dim=-2) for group in groups], dim=-2)


def _angle_delta(reference, current):
    delta = axis_angle_to_matrix(reference).transpose(-2,-1) @ axis_angle_to_matrix(current)
    angle = ((delta.diagonal(dim1=-1, dim2=-2).sum(dim=-1) - 1.)*.5).clamp(-1., 1.).acos()
    return angle * (180 / math.pi)


def _physical_regression(before, after):
    left, right = before["physics"], after["physics"]
    before_faces, after_faces = (quality["intersecting_triangles_by_component"] for quality in (left, right))
    if any(after_faces[key] > value for key,value in before_faces.items()):
        return "new_cad_face"
    old_enclosures, new_enclosures = (quality["components_enclosed_by_human_mesh"] for quality in (left, right))
    if set(new_enclosures) - set(old_enclosures):
        return "new_cad_enclosure"
    if before["physical_lower"] and not after["physical_lower"]:
        return "seat_or_floor_regression"
    if right["maximum_sampled_penetration_mm"] > max(.10, left["maximum_sampled_penetration_mm"] + 1e-4):
        return "new_cad_depth"
    for side in SIDES:
        old, new = before["hands"][side], after["hands"][side]
        if (old["contact"] and not new["contact"] or
                old["contact_legacy"] and not new["contact_legacy"]):
            return "lost_contact"
        if any(count > old["self_triangle_pairs"].get(name,0)
               for name,count in new["self_triangle_pairs"].items()):
            return "new_body_self_intersection"
    return None


class SurfaceMap:
    """Rasterize a posed triangular support into a compact metric height field."""

    def __init__(self, triangles, step=.0016):
        self.step = step
        points = triangles.reshape(-1, 3)
        self.low = points[:, :2].min(axis=0) - 2 * step
        extent = points[:, :2].max(axis=0) - self.low + 2 * step
        self.size = np.ceil(extent / step).astype(int) + 1
        self.height = np.full(tuple(self.size), -np.inf, dtype=np.float32)
        a, b, c = np.moveaxis(triangles, 1, 0)
        u, v = b - a, c - a
        determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        for item in np.flatnonzero(determinant > 1e-8):
            xyz = triangles[item]
            low = np.maximum(0, np.floor((xyz[:, :2].min(axis=0) - self.low) / step).astype(int))
            high = np.minimum(self.size - 1, np.ceil((xyz[:, :2].max(axis=0) - self.low) / step).astype(int))
            xx = np.arange(low[0], high[0] + 1, dtype=int)
            yy = np.arange(low[1], high[1] + 1, dtype=int)
            x = xx[:, None] * step + self.low[0] - a[item, 0]
            y = yy[None, :] * step + self.low[1] - a[item, 1]
            p = (x * v[item, 1] - y * v[item, 0]) / determinant[item]
            q = (u[item, 0] * y - u[item, 1] * x) / determinant[item]
            covered = (p >= 0) & (q >= 0) & (p + q <= 1)
            value = a[item, 2] + p * u[item, 2] + q * v[item, 2]
            key = np.ix_(xx, yy)
            self.height[key] = np.maximum(self.height[key], np.where(covered, value, -np.inf))

    def query(self, xy):
        coordinate = (xy - self.low) / self.step
        nearest = np.rint(coordinate).astype(int)
        good = ((nearest >= 0) & (nearest < self.size)).all(axis=-1)
        nx, ny = np.clip(nearest, 0, self.size - 1).swapaxes(0, -1)
        base = np.floor(coordinate).astype(int)
        ix, iy = np.clip(base, 0, self.size - 2).swapaxes(0, -1)
        a = self.height[ix, iy]
        b = self.height[ix + 1, iy]
        c = self.height[ix, iy + 1]
        d = self.height[ix + 1, iy + 1]
        finite = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
        fx, fy = (coordinate - base).swapaxes(0, -1)
        value = self.height[nx, ny].copy()
        t, s = fx[finite], fy[finite]
        value[finite] = ((1 - t) * ((1 - s) * a[finite] + s * c[finite])
                         + t * ((1 - s) * b[finite] + s * d[finite]))
        return np.where(good, value, -np.inf)


def _choose_xy(wrist, palm_offset, observed, surface, support, state, large):
    """Place wrist XY near the frozen view evidence and the actual support footprint."""
    wrist_xy = wrist[:2]
    angles = np.arange(8) * (math.pi / 4)
    along = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    if not large:
        return np.concatenate((wrist_xy[None], wrist_xy + (np.array([.0025, .006, .010, .013])[:, None, None] * along).reshape(-1, 2)))
    observed_xy = observed[:2] if observed is not None else wrist_xy
    blended = .70 * observed_xy + .30 * wrist_xy
    if state == 0:
        middle = np.array([np.mean(support["x"]), np.mean(support["y"])])
        core = middle - palm_offset[:2]
    else:
        active = surface[np.isfinite(surface[:, 2])]
        footprint = active[:, :2] - palm_offset[:2]
        center = np.median(footprint, axis=0)
        core = footprint[np.linalg.norm(footprint - blended, axis=1).argmin()]
        # Keep anatomical extremes in the proposals so curved fingers can
        # legally clear the thigh's side or front without altering digit angles.
        y = np.quantile(footprint[:, 1], [.18, .45, .72, .91])
        x = np.quantile(footprint[:, 0], [.13, .33, .57, .81, .92])
        contour = np.array(list(product(x, y)))
    offsets_world = (np.array([.008, .016, .027, .041, .061, .081])[:, None, None] * along).reshape(-1,2)
    around_seen = np.r_[wrist_xy[None], observed_xy[None], blended[None], blended + offsets_world]
    around_support = np.r_[core[None], core + offsets_world[::2]]
    if state == 1:
        around_support = np.r_[around_support, center[None], contour]
    stacked = np.r_[around_seen, around_support]
    # Each actual candidate still faces the full 125 mm 3D wrist guard.
    return np.unique(stacked[np.linalg.norm(stacked - wrist_xy, axis=-1) <= .122].round(6), axis=0)


def _candidate_orientations(like, large, state):
    if large:
        angles = (-48,-36,-24,-12,0,12,24,36,48) if state == 1 else (-28,-18,-9,0,9,18,28)
        twist = (-48,-36,-24,-12,0,12,24,36,48) if state == 1 else (-16,-8,0,8,16)
        maximum = 59 if state == 1 else 39
    else:
        angles, twist, maximum = (-12,-8,-4,0,4,8,12), (-4,0,4), 13
    combinations = [values for values in product(angles, angles, twist) if math.hypot(*values) <= maximum]
    rotation = axis_angle_to_matrix(like.new_tensor(combinations)*(math.pi/180)).numpy()
    return np.asarray(combinations, dtype=np.float32), rotation


def _ranked_targets(geometry, surface, joints, world_wrist, asset, evidence, route, i, large, anchor_j):
    """Propose placements using both palm centers and the finite whole-hand footprint."""
    side, state = SIDES[i], route[i]
    vertices = surface.numpy()
    wrist = joints[20+i].numpy()
    patches = _patch_centers(surface, geometry.nomination_basis[i]).numpy() - wrist
    hand = vertices[geometry.measure.hand[side]] - wrist
    hand_faces = geometry.regions[side + "_hand"]
    hand_centroids = vertices[hand_faces].mean(axis=1) - wrist
    skin = np.r_[hand, hand_centroids]
    support = asset["armrests"][side]
    observed = None
    if evidence and bool(evidence["hand_valid"][i,0]):
        proposed = evidence["hand_xyz_m"][i,0].numpy()
        if np.isfinite(proposed).all():
            observed = proposed
    faces = vertices[geometry.measure.thigh[side]]
    local_surface = SurfaceMap(faces, step=.0014 if large else .0018) if state == 1 else None
    low = np.array([support["x"][0],support["y"][0]])
    high = np.array([support["x"][1],support["y"][1]])

    if state == 1:
        query = local_surface.query
    else:
        def query(xy):
            covered = ((xy >= low) & (xy <= high)).all(axis=-1)
            return np.where(covered, support["z"], -np.inf)

    xy = _choose_xy(wrist, patches.mean(axis=0), observed, faces.mean(axis=1), support, state, large)
    angle, matrices = _candidate_orientations(surface,large,state)
    current = anchor_j[20+i].numpy()
    latest = []
    available = 0
    for row, rot in enumerate(matrices):
        offsets = patches @ rot.T
        locations = xy
        if state == 0:
            # Add the closest translation that keeps two tilted palm regions
            # within the finite rail footprint.
            if large or row == 0:
                relative = surface.new_tensor(offsets[None, :, :2] + wrist[:2])
                delta = pair_xy(relative, surface.new_tensor(low[None] + .001), surface.new_tensor(high[None] - .001))[0].numpy()
                locations = np.r_[locations, (wrist[:2] + delta)[None]]
        gg = offsets[None,:,:2] + locations[:,None,:]
        heights = query(gg.reshape(-1,2)).reshape(gg.shape[:-1])
        pg = offsets[None, :, 2] - heights
        a,b = pg[:,[0,0,1]],pg[:,[1,2,2]]
        hi = (.00850 if state == 1 else .00912) - np.maximum(a,b)
        lo = (.00030 if state == 1 else -.00002) - np.minimum(a,b)
        valid = (lo <= hi) & np.isfinite(hi) & np.isfinite(lo)
        xy_distance = np.linalg.norm(locations-current[None,:2],axis=-1)
        allowed = BOUNDS[large]["wrist_mm"] * .001
        vertical = np.sqrt(np.maximum(allowed*allowed - xy_distance*xy_distance, 0.))
        valid &= (xy_distance < allowed)[:,None] & (lo <= (current[2]+vertical)[:,None]) & (hi >= (current[2]-vertical)[:,None])
        usable = valid.any(axis=-1)
        if not usable.any():
            continue
        loc, lo, hi, valid = locations[usable],lo[usable],hi[usable],valid[usable]
        oriented = skin @ rot.T
        if state == 1:
            # Only nomination uses a reduced search. IK ranking below checks
            # all the hand vertices before selecting exact finalists.
            nearest_to_surface = np.argpartition(oriented[:,2],127)[:128]
            oriented = np.r_[oriented[nearest_to_surface],oriented[::41]]
        skin_xy = oriented[None,:,:2] + loc[:,None,:]
        skin_floor = query(skin_xy.reshape(-1,2)).reshape(skin_xy.shape[:-1])
        necessary = (skin_floor - oriented[None,:,2]).max(axis=-1) + (.00035 if state == 0 else .00005)
        lower = np.maximum(lo,necessary[:,None])
        natural = np.clip(wrist[2], np.minimum(lower,hi), hi)
        safe_max = hi - .00010
        safe_mid = .4*natural + .6*safe_max
        for height in (natural, safe_mid):
            feasible = valid & ((lower - hi) < (.004 if large else .007))
            v,p = np.nonzero(feasible)
            if not len(v):
                continue
            goal = np.c_[loc[v],height[v,p]]
            allowed_now = np.linalg.norm(goal-current,axis=-1) <= allowed - .00010
            if not allowed_now.any():
                continue
            v,p,goal = v[allowed_now],p[allowed_now],goal[allowed_now]
            miss = np.maximum(0.,lower[v,p] - hi[v,p])
            available += len(goal)
            visual = goal-wrist
            reference_xy = wrist[:2] if observed is None else observed[:2]
            cost = (.6*np.linalg.norm(visual,axis=-1)
                    + ((.42 if state == 1 else .22) if large else .16)*np.linalg.norm(goal[:,:2]-reference_xy,axis=-1)
                    + .00031*np.linalg.norm(angle[row]) + 14*miss)
            for k in cost.argsort()[:2 if large else 1]:
                latest.append((float(cost[k]), float(miss[k]), goal[k], rot, angle[row]))
    latest.sort(key=lambda x: x[0])
    result = []
    keys = set()
    max_goal = 44 if large else 18
    for cost, miss, goal, rot, vector in latest:
        identity = tuple(np.r_[goal*1000,vector].round(1))
        if identity in keys:
            continue
        keys.add(identity)
        result.append((surface.new_tensor(goal), surface.new_tensor(rot) @ world_wrist,
                       float(cost), float(miss), vector.tolist()))
        if len(result) == max_goal:
            break
    # Swivel-only proposals retain a useful geometry diagnostic when the
    # contact itself is already possible and no wrist shift is required.
    result.append((joints[20+i], world_wrist, 0., 0., [0.,0.,0.]))
    if state == 0:
        # Local scalar support correction is cheaper and safer when the
        # wrist and palm already overlap the correct finite rail.
        current_palm = patches + wrist
        covered = ((current_palm[:,:2] >= low) & (current_palm[:,:2] <= high)).all(axis=-1)
        wanted = np.sort(current_palm[covered,2] - support["z"])
        if len(wanted) >= 2:
            nominal = .0088 - wanted[1]
            for dz in (nominal, nominal+.0006, nominal-.0007):
                literal = (joints[20+i]+surface.new_tensor([0.,0.,dz]))
                if (literal-anchor_j[20+i]).norm() * 1000 <= BOUNDS[large]["wrist_mm"]:
                    result.append((literal,world_wrist,abs(dz)*.8,0.,[0.,0.,0.]))
    return result, available, local_surface


def _proxy_depth(positions, low, high):
    """Maximum interior Box SDF depth for any selected upper surface sample."""
    point = positions[:, :, None, :]
    return (-box_sdf(point,low,high)).clamp_min(0.).flatten(1).amax(dim=-1)


def _preferred_swivel(joints, i):
    # Choose the pole direction which moves the elbow towards the anatomical
    # exterior. Coordinates use the hips so the sign follows a turned person.
    lateral = joints[2,:2] - joints[1,:2]
    lateral = lateral / lateral.norm().clamp_min(1e-8)
    exterior = torch.cat((lateral * (-1 if i == 0 else 1), lateral.new_zeros(1)))
    axis = joints[20+i] - joints[16+i]
    axis = axis / axis.norm().clamp_min(1e-8)
    pole = joints[18+i] - joints[16+i]
    return 1 if float(torch.dot(torch.linalg.cross(axis,pole),exterior)) >= 0 else -1


def _solve_ranked(model, geometry, q, t, surface, joints, asset, evidence, route, i, large, anchor_q, anchor_j):
    base_j, base_r = model.decoder.frames(q[None],t[None])
    begin = perf_counter()
    placement, eligible, support_map = _ranked_targets(geometry,surface,joints,base_r[0,20+i],asset,
                                                       evidence,route,i,large,anchor_j)
    outward = _preferred_swivel(joints,i)
    values = [0,3,6,9,12,15,18,22] if not large else [0,6,13,22,34,46]
    swivel_degrees = [0] + [signed*value*outward for value in values[1:] for signed in (1,-1)]
    options = torch.cartesian_prod(torch.arange(len(placement)),torch.arange(len(swivel_degrees)))
    skin, arm_faces, forearm_ids, hand_ids, patches = geometry.get_skin(i)
    target = torch.stack([row[0] for row in placement])
    rotation = torch.stack([row[1] for row in placement])
    geometry_cost = surface.new_tensor([row[2] for row in placement])
    lows = surface.new_tensor([b["min"] for b in asset["collision_boxes"]])
    highs = surface.new_tensor([b["max"] for b in asset["collision_boxes"]])
    lower = surface[geometry.regions["torso"]].numpy()[...,[1,2,0]] * np.array([1.,-1.,-1.])
    upper = surface[geometry.regions["torso"]].numpy()[...,[1,2,0]]
    chest_lower, chest_upper = SurfaceMap(lower,step=.004), SurfaceMap(upper,step=.004)
    arm_results = []
    state = route[i]
    support = asset["armrests"][SIDES[i]]
    visual_tips = surface.new_tensor(swivel_degrees)
    arm_joint_idx = list(ARM[i])
    motion_start = perf_counter()
    roi = torch.cat((hand_ids, arm_faces.flatten())).unique(sorted=True)
    center_slots = arm_faces[::2]
    for batch in options.split(40):
        a, b = batch.T
        n = len(a)
        g = base_j[:,20:22].expand(n,-1,-1).clone()
        frames = base_r[:,20:22].expand(n,-1,-1,-1).clone()
        g[:, i], frames[:, i] = target[a], rotation[a]
        s = surface.new_zeros((n,2))
        s[:,i] = visual_tips[b]*(math.pi/180)
        active = torch.zeros((n,2),dtype=torch.bool)
        active[:,i] = True
        solved, elbows, actual = model.decoder.solve(q[None].expand(n,-1,-1),base_j.expand(n,-1,-1),
                    base_r.expand(n,-1,-1,-1),g,frames,s,active)
        angle = _angle_delta(anchor_q[arm_joint_idx],solved[:,arm_joint_idx])
        wrist_motion = (actual[:,i] - anchor_j[20+i]).norm(dim=-1)
        wrist_error = (actual[:,i]-target[a]).norm(dim=-1)
        ok = (angle.amax(dim=-1) <= BOUNDS[large]["angles_deg"]) & (
            wrist_motion <= BOUNDS[large]["wrist_mm"]*.001) & (wrist_error < (.0025 if large else .0015))
        keep = ok.nonzero().flatten()
        if not len(keep):
            continue
        trial = solved[keep]
        skin_mesh, _ = torch.vmap(skin)(trial,t[None].expand(len(keep),-1))
        placed = _patch_centers(skin_mesh,patches)
        proxies = torch.cat((skin_mesh[:,roi],skin_mesh[:,center_slots].mean(dim=2)),dim=1)
        # Skip CAD boxes wholly outside the upper batch, preserving the exact
        # same SDF for remaining CAD boxes.
        top, bottom = proxies.amax(dim=(0,1)), proxies.amin(dim=(0,1))
        needed = ((top > lows) & (bottom < highs)).all(dim=-1)
        sdf = _proxy_depth(proxies,lows[needed],highs[needed]) if needed.any() else surface.new_zeros(len(keep))
        upper_points = skin_mesh[:,forearm_ids].numpy()[...,[1,2,0]]
        yz = upper_points[...,:2].reshape(-1,2)
        xx = upper_points[...,2]
        high = chest_upper.query(yz).reshape(xx.shape)
        low = -chest_lower.query(yz*np.array([1.,-1.])).reshape(xx.shape)
        cortex = np.maximum(0.,np.minimum(high-xx,xx-low)).max(axis=-1)
        if state == 1:
            palms = placed.numpy()
            pp = palms[...,:2].reshape(-1,2)
            gap = palms[...,2] - support_map.query(pp).reshape(palms.shape[:-1])
            fingers = skin_mesh[:,hand_ids].numpy()
            terrain = support_map.query(fingers[...,:2].reshape(-1,2)).reshape(fingers.shape[:-1])
            hand_intrusion = np.maximum(0., (terrain-fingers[...,2]).max(axis=-1))
            lo = 0.
        else:
            palms = placed.numpy()
            box_min = np.array([support["x"][0], support["y"][0]])
            box_max = np.array([support["x"][1], support["y"][1]])
            use = ((palms[...,:2] >= box_min) & (palms[...,:2] <= box_max)).all(axis=-1)
            gap = np.where(use,palms[...,2]-support["z"],np.inf)
            lo = -.0001
            hand_intrusion = np.zeros(len(keep))
        residual = np.maximum(lo-gap,np.maximum(0.,gap-.010))
        second = np.sort(residual,axis=-1)[:,1]
        # Preserve clearance from CAD and torso before invoking any full
        # triangle intersections. The soft costs still allow novel valid
        # poses near the rasterized edge to make the final exact shortlist.
        risk = sdf.numpy()*21 + cortex*22 + hand_intrusion*16
        if state == 0:
            orientation = np.cross(palms[:,1]-palms[:,0],palms[:,2]-palms[:,0])
            downward = orientation[:,2]*(1-2*i) / np.maximum(np.linalg.norm(orientation,axis=-1),1e-8)
            risk += np.maximum(.515-downward,0.)*.20
        priority = (np.minimum(second,.045)*54 + risk + geometry_cost[a[keep]].numpy()
                    + .00032*angle[keep].sum(dim=-1).numpy() + .045*wrist_error[keep].numpy())
        for k,m in enumerate(keep):
            size = float(second[k]*1000)
            pos = int(a[m])
            arm_results.append((float(priority[k]), trial[k], dict(
                target_mm=(target[pos]*1000).tolist(), swivel_deg=swivel_degrees[int(b[m])],
                preferred_outward_sign=outward, wrist_delta_mm=float(wrist_motion[m]*1000),
                shoulder_elbow_wrist_delta_deg=angle[m].tolist(),
                coarse_cad_penetration_mm=float(sdf[k]*1000),
                coarse_torso_penetration_mm=float(cortex[k]*1000),
                coarse_thigh_penetration_mm=float(hand_intrusion[k]*1000),
                coarse_second_palm_deficit_mm=size if math.isfinite(size) else None,
                world_wrist_rotation_vector_deg=placement[pos][4],
            ), skin_mesh[k,arm_faces]))
    preferred = sorted(arm_results,key=lambda row:row[0])
    # Different IK poles often lead to identical natural targets. Avoid
    # spending all exact trials on variants of one wrist placement.
    retained, seen = [], set()
    nearly = []
    rails = [box for box in asset["collision_boxes"] if box["name"].startswith("armrest_")]
    for row in preferred:
        trace = row[2]
        family = (tuple(round(x/2) for x in trace["target_mm"]),
                  tuple(round(x/5) for x in trace["world_wrist_rotation_vector_deg"]),
                  round(trace["swivel_deg"]/8))
        if family in seen:
            continue
        seen.add(family)
        if state == 0 and len(seen) <= 40:
            faces = row[3].numpy()
            hit = sum(triangle_box_hits(faces,box["min"],box["max"]) for box in rails)
            trace["arm_rail_proxy_faces"] = hit
            if hit:
                nearly.append(row[:3])
                continue
        if len(seen) > 40:
            break
        retained.append(row[:3])
        if len(retained) == 5:
            break
    if len(retained) < 5:
        retained.extend(nearly[:5-len(retained)])
    return retained, dict(geometry_candidates=eligible, ik_trials=len(options), bounded_trials=len(preferred),
                           nomination_ms=(motion_start-begin)*1000, proxy_ik_ms=(perf_counter()-motion_start)*1000)


def _fixed_wrist_swivel(model, geometry, pose, translation, asset, route, side, baseline):
    """Recheck the validated simple swivels without changing wrist target or orientation."""
    q, t = pose[None], translation[None]
    joints, frames = model.decoder.frames(q,t)
    active = torch.zeros(1,2,dtype=torch.bool)
    active[0,side] = True
    target = joints[:,20:22]
    _, original_joints = model.body(pose, translation, mesh=False)
    name = SIDES[side]
    before = baseline["hands"][name]
    angles = pose.new_zeros((1,2))
    checked = 0
    for degrees in (-2,2,-4,4,-6,6,-8,8,-10,10):
        angles[0,side] = math.radians(degrees)
        simulated, _, _ = model.decoder.solve(q,joints,frames,target,frames[:,20:22],angles,active)
        motion = _angle_delta(pose[list(ARM[side])], simulated[0,list(ARM[side])])
        if float(motion.max()) > 15.:
            continue
        v, j = model.body(simulated[0], translation)
        checked += 1
        after, = geometry.hand_stats(v.numpy(), asset, route, sides=(side,)).values()
        if not (after["contact_legacy"] and after["all_clear"]) or after["thigh_patches"] < before["thigh_patches"]:
            continue
        profile, surface, joints_w = geometry.profile(simulated[0], translation, asset, route)
        if _physical_regression(baseline, profile):
            continue
        return simulated[0], profile, surface, joints_w, dict(
            applied=True, approach="fixed_wrist_swivel", swivel_deg=degrees,
            shoulder_elbow_wrist_delta_deg=motion.tolist(),
            wrist_delta_mm=float((j[20+side]-original_joints[20+side]).norm()*1000.),
            strict_two_patch_support=after["contact"], archived_contact_preserved=after["contact_legacy"],
            exact_trials=checked,
        )
    return None


@torch.inference_mode()
def refine_upper(model, pose, translation, asset, evidence, route, *, large=False,
                 anchor_pose=None, anchor_translation=None):
    """Refine only requested contact arms. Route always comes from frozen v1."""
    route = [int(state) for state in route]
    if (len(route) != 2 or any(x not in (0, 1, 2) for x in route) or
            pose.shape != (55,3) or translation.shape != (3,)):
        raise ValueError("Expected one SMPL-X pose, metric translation and two fixed gate states")
    if route == [2,2] or any(side not in asset.get("armrests", {}) for side in SIDES):
        return pose, dict(route=route, applied=False, reason="no_active_supported_arm")
    geometry = _geometry(model)
    q = pose.clone()
    before, surface, joints = geometry.profile(q, translation, asset, route)
    reference_pose = pose if anchor_pose is None else anchor_pose
    if anchor_pose is None and anchor_translation is None:
        initial_joints = joints
    else:
        reference_t = translation if anchor_translation is None else anchor_translation
        _, initial_joints = model.body(reference_pose,reference_t,mesh=False)
    base = before
    report = []
    for i, side in enumerate(SIDES):
        state = base["hands"][side]
        if route[i] == 2 or state["contact"] and state["all_clear"]:
            report.append(dict(side=side, applied=False, reason="free_or_already_valid"))
            continue
        simple = None
        if route[i] == 1 and state["furniture_triangle_counts"] and state["contact_legacy"]:
            clean = _fixed_wrist_swivel(model, geometry, q, translation, asset, route, i, base)
            if clean is not None:
                q, base, surface, joints, simple = clean
                if base["hands"][side]["contact"]:
                    report.append(dict(side=side, **simple))
                    continue
        trials, search = _solve_ranked(model,geometry,q,translation,surface,joints,asset,evidence,
                                      route,i,large,reference_pose,initial_joints)
        exact_begin = perf_counter()
        rejected = {}
        row = dict(side=side, applied=simple is not None, proposals=search["ik_trials"],
                   motion_feasible=search["bounded_trials"], exact_tried=0, rejected=rejected,
                   fixed_wrist_swivel=simple, search=search)
        best_variation = None
        for _, trial, detail in trials:
            trial_surface, trial_joints = model.body(trial, translation)
            hand, = geometry.hand_stats(trial_surface.numpy(), asset, route, sides=(i,)).values()
            row["exact_tried"] += 1
            if not (hand["contact"] and hand["all_clear"]):
                key = "contact" if not hand["contact"] else "arm_collision"
                if hand["contact"] and not hand["all_clear"] and hand["self_triangle_pairs"]:
                    key = "body_self_intersection"
                rejected[key] = rejected.get(key,0) + 1
                metric = (not hand["contact"], sum(hand["furniture_triangle_counts"].values()),
                          sum(hand["self_triangle_pairs"].values()), hand["contact_residual_mm"])
                if best_variation is None or metric < best_variation[0]:
                    best_variation = metric, hand, detail
                continue
            after, refined_v, refined_j = geometry.profile(trial,translation,asset,route,
                                                          vertices=trial_surface,joints=trial_joints)
            veto = _physical_regression(base, after)
            if veto:
                rejected[veto] = rejected.get(veto,0) + 1
                continue
            q, base, surface, joints = trial, after, refined_v, refined_j
            row.update(detail, applied=True)
            break
        if best_variation is not None and "target_mm" not in row:
            row["best_rejected"] = dict(deficit=best_variation[0], hand=best_variation[1],
                                        detail=best_variation[2])
        row["exact_ms"] = (perf_counter()-exact_begin)*1000
        report.append(row)
    locked = sorted(set(range(55)).difference(*(ARM[i] for i in range(2) if route[i] != 2)))
    assert torch.equal(pose[locked],q[locked])
    return q, dict(route=route, bounds=BOUNDS[large], applied=not torch.equal(pose,q),
                   before=before, after=base, moves=report, locked_pose_exact=True)
