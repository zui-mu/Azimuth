"""Inference-only hand support and arm collision refinement using bounded SMPL-X IK."""
from collections import Counter, defaultdict
from itertools import product
import math
from time import perf_counter

import numpy as np
import torch

from azimuth.core.collision import assess_mesh, triangle_box_hits
from azimuth.prediction.unified import BodySubset, axis_angle_to_matrix, box_sdf, pair_xy
from azimuth.solver.policy import resolve_policy

from . import contact_geometry

SIDES = ("left", "right")
STATE_NAMES = ("rail", "thigh", "free")
ARM = ((16, 18, 20), (17, 19, 21))
PATCHES = ("heel", "radial", "ulnar")
BOUNDS = {
    False: dict(angles_deg=15., wrist_mm=15., swivel_deg=22.),
    True: dict(angles_deg=55., wrist_mm=125., swivel_deg=56.),
}


def evaluate_thigh_contact(hand_stats, self_triangle_pairs=None, furniture_triangle_counts=None,
                           *, rail_contact=None):
    """Separate historical thigh contact semantics from double-patch contact quality."""
    hand_stats = hand_stats or {}
    patches = hand_stats.get("patches") or {}
    gap_values = []
    patch_gaps = {}
    for name in PATCHES:
        raw = (patches.get(name) or {}).get("thigh_gap_mm")
        if raw is None or isinstance(raw, bool) or not math.isfinite(float(raw)):
            patch_gaps[name] = None
            gap_values.append(None)
        else:
            value = float(raw)
            patch_gaps[name] = value
            gap_values.append(value)
    valid_gaps = [g for g in gap_values if g is not None]
    coverage_count = int(hand_stats.get("thigh_coverage", len(valid_gaps)) or 0)
    min_gap = min(valid_gaps) if valid_gaps else None
    second_gap = sorted(valid_gaps)[1] if len(valid_gaps) >= 2 else None
    contact_patch_count = int(sum(1 for g in valid_gaps if 0.0 <= g <= 10.0))
    if rail_contact is None:
        rail = hand_stats.get("rail")
        rail_contact = bool(rail.get("contact")) if isinstance(rail, dict) else bool(rail)
    max_inside_raw = hand_stats.get("max_vertical_inside_mm", 0.0)
    max_inside = 0.0 if max_inside_raw is None else float(max_inside_raw)
    inside_vertices = int(hand_stats.get("inside_vertices", 0) or 0)
    unknown_columns = int(hand_stats.get("unknown_columns", 0) or 0)
    self_clear = bool(hand_stats.get("self_clear", max_inside <= 2.0))
    internal_ok = bool(self_clear and max_inside <= 2.0)
    semantic_contact = bool(
        coverage_count >= 2 and len(valid_gaps) >= 2 and min_gap is not None
        and -0.1 <= min_gap <= 10.0 and not rail_contact and internal_ok
    )
    strict_two_patch_support = bool(semantic_contact and contact_patch_count >= 2)
    self_pairs = int(sum(int(v) for v in (self_triangle_pairs or {}).values()))
    furniture_hits = int(sum(int(v) for v in (furniture_triangle_counts or {}).values()))
    geometry_clear = bool(semantic_contact and internal_ok and self_pairs == 0 and furniture_hits == 0)
    residuals = [30.0 if g is None else max(-g, 0.0, g - 10.0) for g in gap_values]
    contact_residual_mm = float(min(residuals))
    secondary_support_residual_mm = float(sorted(residuals)[1])
    reasons = []
    if coverage_count < 2 or len(valid_gaps) < 2:
        reasons.append("insufficient_thigh_coverage")
    if min_gap is None:
        reasons.append("no_valid_thigh_gap")
    elif not (-0.1 <= min_gap <= 10.0):
        reasons.append("min_gap_outside_contact_window")
    if rail_contact:
        reasons.append("rail_contact_conflict")
    if not internal_ok:
        reasons.append("hand_internal_penetration")
    if self_pairs:
        reasons.append("body_self_intersection")
    if furniture_hits:
        reasons.append("furniture_collision")
    return {
        "coverage_count": coverage_count,
        "valid_gaps_mm": valid_gaps,
        "patch_gaps_mm": patch_gaps,
        "min_gap_mm": min_gap,
        "second_gap_mm": second_gap,
        "contact_patch_count": contact_patch_count,
        "semantic_contact": semantic_contact,
        "strict_two_patch_support": strict_two_patch_support,
        "geometry_clear": geometry_clear,
        "contact_residual_mm": contact_residual_mm,
        "secondary_support_residual_mm": secondary_support_residual_mm,
        "max_vertical_inside_mm": max_inside,
        "inside_vertices": inside_vertices,
        "unknown_columns": unknown_columns,
        "self_clear": self_clear,
        "self_triangle_pairs": self_pairs,
        "furniture_triangle_hits": furniture_hits,
        "gap_spread_mm": (max(valid_gaps) - min(valid_gaps)) if len(valid_gaps) >= 2 else None,
        "rejection_reasons": reasons,
    }


class ExactBudget:
    """Shared exact-check budget and accounting for one hand across search branches."""

    def __init__(self, max_unique):
        self.max_unique = int(max_unique)
        self._keys = set()
        self.unique_exact_candidates = 0
        self.exact_checked_total = 0
        self.duplicate_candidates = 0
        self.per_branch = Counter()
        self.branch_unique = Counter()
        self.per_side = Counter()
        self.budget_exhausted = False
        self.first_feasible_rank = None
        self.first_accepted_rank = None

    @staticmethod
    def key(pose, translation):
        pose_array = np.round(pose.detach().cpu().numpy().astype(np.float64), 5)
        trans_array = np.round(translation.detach().cpu().numpy().astype(np.float64), 5)
        return pose_array.tobytes() + trans_array.tobytes()

    def try_register(self, pose, translation, side, branch):
        self.exact_checked_total += 1
        self.per_branch[branch] += 1
        self.per_side[SIDE_FOR_BUDGET.get(side, side)] += 1
        key = self.key(pose, translation)
        if key in self._keys:
            self.duplicate_candidates += 1
            return "duplicate"
        if self.unique_exact_candidates >= self.max_unique:
            self.budget_exhausted = True
            return "exhausted"
        self._keys.add(key)
        self.unique_exact_candidates += 1
        self.branch_unique[branch] += 1
        return "ok"

    def summary(self):
        return {
            "max_unique": self.max_unique,
            "unique_exact_candidates": int(self.unique_exact_candidates),
            "exact_checked_total": int(self.exact_checked_total),
            "duplicate_candidates": int(self.duplicate_candidates),
            "exact_checked_per_branch": {str(k): int(v) for k, v in sorted(self.per_branch.items())},
            "unique_exact_per_branch": {str(k): int(v) for k, v in sorted(self.branch_unique.items())},
            "exact_checked_per_side": {str(k): int(v) for k, v in sorted(self.per_side.items())},
            "first_feasible_rank": self.first_feasible_rank,
            "first_accepted_rank": self.first_accepted_rank,
            "budget_exhausted": bool(self.budget_exhausted),
        }


SIDE_FOR_BUDGET = {0: "left", 1: "right", "left": "left", "right": "right"}


def _real_contact_evidence(evidence, i, route_state, gate_sides, side_name, hand_state):
    """Estimate evidence strength from real observations, gate and geometry only."""
    details = {"valid_points": 0, "valid_views_support": 0, "wrist_confidence": 0.0,
               "mean_confidence": 0.0, "gate_probability": None, "geometric_contact": False,
               "reasons": [], "strong": False, "moderate": False}
    if evidence:
        valid = evidence.get("hand_valid")
        confidence = evidence.get("hand_confidence")
        points = evidence.get("hand_xyz_m")
        if valid is not None and confidence is not None and points is not None:
            v = torch.as_tensor(valid[i]).bool()
            c = torch.as_tensor(confidence[i]).float()
            finite = torch.isfinite(torch.as_tensor(points[i])).all(dim=-1)
            good = v & finite & (c >= 0.2)
            details["valid_points"] = int(good.sum())
            details["valid_views_support"] = int(good.sum())
            details["mean_confidence"] = float(c[good].mean()) if bool(good.any()) else 0.0
            details["wrist_confidence"] = float(c[0]) if bool(good[0]) else 0.0
    if gate_sides and side_name in gate_sides:
        probabilities = gate_sides[side_name].get("probabilities")
        if probabilities is not None and 0 <= route_state < len(probabilities):
            details["gate_probability"] = float(probabilities[route_state])
    contact_eval = (hand_state or {}).get("thigh_contact") or {}
    geometric = bool((hand_state or {}).get("semantic_contact") or (hand_state or {}).get("contact")
                     or contact_eval.get("semantic_contact"))
    details["geometric_contact"] = geometric
    strong_visual = details["valid_points"] >= 2 and details["wrist_confidence"] >= 0.25
    strong_gate = details["gate_probability"] is not None and details["gate_probability"] >= 0.5
    details["strong"] = bool(strong_visual or strong_gate)
    details["moderate"] = bool(details["valid_points"] >= 1 or geometric
                               or (details["gate_probability"] is not None
                                   and details["gate_probability"] >= 0.25))
    if details["valid_points"] == 0:
        details["reasons"].append("missing_or_low_confidence_hand_evidence")
    if not details["strong"]:
        details["reasons"].append("no_strong_visual_or_gate_support")
    return details


def _stage_caps(evidence_info, policy):
    caps = tuple(int(x) for x in getattr(policy, "upper_exact_budgets", (5, 12, 24, 48)))
    caps = sorted(caps) or [5]
    if not getattr(policy, "staged_budget", False):
        return int(caps[-1])
    if evidence_info.get("strong"):
        return int(caps[-1])
    if evidence_info.get("moderate"):
        return int(caps[min(2, len(caps) - 1)])
    return int(caps[min(1, len(caps) - 1)])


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
            legacy_contact = {
                "rail": rail["contact"],
                "thigh": thigh_patches >= 2 and stats["thigh"] and stats["self_clear"],
                "free": stats["free"],
            }[state]
            contact_legacy = bool(stats[state]) and bool(stats["self_clear"])
            thigh_eval = evaluate_thigh_contact(
                stats, body, any_cad, rail_contact=rail["contact"])
            if state == "thigh":
                semantic_contact = bool(thigh_eval["semantic_contact"])
            else:
                semantic_contact = bool(contact_legacy)
            contact = legacy_contact
            if state == "rail":
                residuals = [max(-.1 - h, 0., h - 10.) if ok else 30.
                             for h, ok in zip(rail["gaps_mm"], rail["covered"], strict=True)]
            elif state == "thigh":
                residuals = [30. if h is None else max(-h, 0., h - 10.) for h in gaps]
            else:
                residuals = [0., 0.]
            result[side] = dict(
                state=state, contact=bool(contact), all_clear=bool(not any_cad and not body and stats["self_clear"]),
                contact_legacy=contact_legacy, semantic_contact=semantic_contact,
                strict_two_patch_support=bool(thigh_eval["strict_two_patch_support"]),
                thigh_contact=thigh_eval,
                thigh_patches=thigh_patches, thigh_gap_mm=gaps, rail=rail,
                hand_thigh_penetration_mm=stats["max_vertical_inside_mm"],
                furniture_triangle_counts=any_cad, rail_hand_triangles=rail_fingers,
                rail_forearm_triangles=rail_arm, self_triangle_pairs=body,
                contact_residual_mm=float(sorted(residuals)[1]),
            )
        return result

    def profile(self, q, t, asset, route, *, vertices=None, joints=None, semantic=False):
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
        contact_key = "semantic_contact" if semantic else "contact"
        missing = sum(not x[contact_key] for x in active)
        collisions = sum(sum(x["furniture_triangle_counts"].values()) for x in active)
        self_pairs = {}
        for row in hands.values():
            self_pairs.update(row["self_triangle_pairs"])
        return dict(
            hands=hands, physics=physical, physical_lower=_valid_lower(physical),
            all_contacts_clear=all(row[contact_key] and row["all_clear"] for row in hands.values()),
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
def upper_quality(model, pose, translation, asset, route, *, vertices=None, semantic=False):
    """Exact inference-only quality for before/after or alternative start selection."""
    if "armrests" not in asset or not all(side in asset["armrests"] for side in SIDES):
        return dict(hands={}, physics={}, physical_lower=True, all_contacts_clear=True, deficit=(0,0,0,0.))
    return _geometry(model).profile(pose, translation, asset, route, vertices=vertices,
                                    semantic=semantic)[0]


def _patch_centers(vertices, groups):
    return torch.stack([vertices[..., group, :].mean(dim=-2) for group in groups], dim=-2)


def _angle_delta(reference, current):
    delta = axis_angle_to_matrix(reference).transpose(-2,-1) @ axis_angle_to_matrix(current)
    angle = ((delta.diagonal(dim1=-1, dim2=-2).sum(dim=-1) - 1.)*.5).clamp(-1., 1.).acos()
    return angle * (180 / math.pi)


def _physical_regression(before, after, *, policy=None):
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
    semantic = bool(policy is not None and getattr(policy, "semantic_contact", False))
    for side in SIDES:
        old, new = before["hands"][side], after["hands"][side]
        if semantic:
            old_contact = old.get("semantic_contact")
            new_contact = new.get("semantic_contact")
        else:
            old_contact = old["contact"] or old["contact_legacy"]
            new_contact = new["contact"] or new["contact_legacy"]
        if old_contact and not new_contact:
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


def _diversity_bin(trace):
    def bucket(value, size):
        return int(round(float(value) / float(size)))
    cad = bucket(trace.get("coarse_cad_penetration_mm", 0.0), 1.0)
    thigh = bucket(trace.get("coarse_thigh_penetration_mm", 0.0), 1.0)
    deficit = trace.get("coarse_second_palm_deficit_mm")
    deficit_bucket = 99 if deficit is None or not math.isfinite(deficit) else bucket(deficit, 5.0)
    target = tuple(bucket(x, 20.0) for x in trace.get("target_mm", (0.0, 0.0, 0.0)))
    swivel = bucket(trace.get("swivel_deg", 0.0), 16.0)
    return (cad, thigh, deficit_bucket, target, swivel)


def _diverse_tail(rows):
    """Interleave distinct proxy failure/placement bins while preserving the top five."""
    if len(rows) <= 1:
        return rows
    seen, first, first_indices = set(), [], set()
    for index, row in enumerate(rows):
        key = _diversity_bin(row[2])
        if key in seen:
            continue
        seen.add(key)
        first.append(row)
        first_indices.add(index)
    return first + [row for index, row in enumerate(rows) if index not in first_indices]


def _adaptive_exact_limit(available, policy, contact_evidence):
    if policy is None or not getattr(policy, "adaptive_upper_search", False):
        return min(5, available)
    budgets = tuple(getattr(policy, "upper_exact_budgets", (5, 12, 24, 48)))
    allowed = max(budgets) if contact_evidence else min(max(budgets), 24)
    return int(allowed)


def _solve_ranked(model, geometry, q, t, surface, joints, asset, evidence, route, i, large, anchor_q, anchor_j,
                  *, max_candidates=5, seen_limit=41):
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
        rail_window = 40 if seen_limit <= 41 else seen_limit - 1
        if state == 0 and len(seen) <= rail_window:
            faces = row[3].numpy()
            hit = sum(triangle_box_hits(faces,box["min"],box["max"]) for box in rails)
            trace["arm_rail_proxy_faces"] = hit
            if hit:
                nearly.append(row[:3])
                continue
        if len(seen) > seen_limit - 1:
            break
        retained.append(row[:3])
        if len(retained) == max_candidates:
            break
    if len(retained) < max_candidates:
        retained.extend(nearly[:max_candidates-len(retained)])
    if len(retained) > 5:
        retained = retained[:5] + _diverse_tail(retained[5:])
    return retained, dict(geometry_candidates=eligible, ik_trials=len(options), bounded_trials=len(preferred),
                           nomination_ms=(motion_start-begin)*1000, proxy_ik_ms=(perf_counter()-motion_start)*1000,
                           unique_candidate_count=len(retained), proxy_ranked_count=len(preferred),
                           max_candidates=max_candidates, seen_limit=seen_limit)


def _fixed_wrist_swivel(model, geometry, pose, translation, asset, route, side, baseline, *,
                        policy=None, large=False, budget=None, branch="fixed_swivel"):
    """Recheck swivels at a fixed wrist target/orientation to remove arm collisions."""
    semantic = bool(policy is not None and getattr(policy, "semantic_contact", False))
    q, t = pose[None], translation[None]
    joints, frames = model.decoder.frames(q, t)
    active = torch.zeros(1, 2, dtype=torch.bool)
    active[0, side] = True
    target = joints[:, 20:22]
    _, original_joints = model.body(pose, translation, mesh=False)
    name = SIDES[side]
    before = baseline["hands"][name]
    angles = pose.new_zeros((1, 2))
    checked = 0
    joint_ik = bool(policy is not None and getattr(policy, "elbow_joint_ik", False))
    max_swivel = float(BOUNDS[large]["swivel_deg"]) if joint_ik else 22.0
    motion_limit = BOUNDS[large]["angles_deg"] if joint_ik else 15.0
    angle_list = (-2, 2, -4, 4, -6, 6, -8, 8, -10, 10)
    if joint_ik:
        angle_list = (-2, 2, -4, 4, -6, 6, -8, 8, -10, 10, -14, 14, -18, 18)
    for degrees in angle_list:
        if abs(degrees) > max_swivel + 1e-6:
            continue
        angles[0, side] = math.radians(degrees)
        simulated, _, _ = model.decoder.solve(q, joints, frames, target, frames[:, 20:22], angles, active)
        motion = _angle_delta(pose[list(ARM[side])], simulated[0, list(ARM[side])])
        if float(motion.max()) > motion_limit:
            continue
        if budget is not None:
            status = budget.try_register(simulated[0], translation, side, branch)
            if status == "duplicate":
                continue
            if status == "exhausted":
                return None
        v, j = model.body(simulated[0], translation)
        checked += 1
        after, = geometry.hand_stats(v.numpy(), asset, route, sides=(side,)).values()
        contact_ok = after.get("semantic_contact") if semantic else after["contact_legacy"]
        if not (contact_ok and after["all_clear"]) or after["thigh_patches"] < before["thigh_patches"]:
            continue
        profile, surface, joints_w = geometry.profile(simulated[0], translation, asset, route,
                                                      semantic=semantic)
        if _physical_regression(baseline, profile, policy=policy):
            continue
        detail = dict(
            applied=True, approach="fixed_wrist_swivel", swivel_deg=degrees,
            shoulder_elbow_wrist_delta_deg=motion.tolist(),
            wrist_delta_mm=float((j[20 + side] - original_joints[20 + side]).norm() * 1000.),
            strict_two_patch_support=after.get("strict_two_patch_support", after["contact"]),
            semantic_contact=bool(contact_ok), archived_contact_preserved=after["contact_legacy"],
            exact_trials=checked,
        )
        if policy is not None:
            detail["thigh_contact"] = after.get("thigh_contact")
        return simulated[0], profile, surface, joints_w, detail
    return None


def _exact_probe(model, geometry, base, trial, translation, asset, route, i, *, policy=None):
    semantic = bool(policy is not None and getattr(policy, "semantic_contact", False))
    trial_surface, trial_joints = model.body(trial, translation)
    hand, = geometry.hand_stats(trial_surface.numpy(), asset, route, sides=(i,)).values()
    contact_key = "semantic_contact" if semantic else "contact"
    contact_ok = bool(hand.get(contact_key))
    all_clear = bool(hand.get("all_clear"))
    contact_feasible = bool(contact_ok and all_clear)
    key = None
    after = None
    refined_v = None
    refined_j = None
    veto = None
    if not contact_feasible:
        key = "contact" if not contact_ok else "arm_collision"
        if contact_ok and not all_clear and hand["self_triangle_pairs"]:
            key = "body_self_intersection"
    else:
        after, refined_v, refined_j = geometry.profile(
            trial, translation, asset, route, vertices=trial_surface, joints=trial_joints,
            semantic=semantic)
        veto = _physical_regression(base, after, policy=policy)
        if veto:
            key = veto
    if semantic:
        thigh_eval = hand.get("thigh_contact") or {}
        metric = (not contact_ok, sum(hand["furniture_triangle_counts"].values()),
                  sum(hand["self_triangle_pairs"].values()),
                  float(thigh_eval.get("secondary_support_residual_mm", hand["contact_residual_mm"])),
                  float(thigh_eval.get("contact_residual_mm", hand["contact_residual_mm"])))
    else:
        metric = (not hand["contact"], sum(hand["furniture_triangle_counts"].values()),
                  sum(hand["self_triangle_pairs"].values()), hand["contact_residual_mm"])
    return {
        "hand": hand, "surface": trial_surface, "joints": trial_joints,
        "after": after, "refined_v": refined_v, "refined_j": refined_j,
        "rejection_key": key, "veto": veto, "metric": metric,
        "contact_feasible": contact_feasible,
    }


def _dominant_rejection(rejected):
    if not rejected:
        return None
    return sorted(rejected.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _seed_failure_category(hand, reason_key):
    """Classify a failed exact candidate into an actionable local seed category."""
    gaps = [g for g in hand.get("thigh_gap_mm", []) if g is not None]
    min_gap = min(gaps) if gaps else None
    penetration = float(hand.get("hand_thigh_penetration_mm", 0.0) or 0.0)
    pairs = hand.get("self_triangle_pairs", {}) or {}
    if reason_key == "body_self_intersection" or any(
            ("forearm" in key or "torso" in key) and value for key, value in pairs.items()):
        return "forearm_torso_self_intersection"
    if reason_key == "arm_collision" or any(hand.get("furniture_triangle_counts", {}).values()):
        return "furniture_or_arm_collision"
    if penetration > 0.2 or (min_gap is not None and min_gap < -0.1):
        return "penetration"
    if reason_key == "contact" and not any(pairs.values()) and penetration <= 0.2:
        return "contact_insufficient_clear"
    return str(reason_key or "other")


def _closest_points_on_triangles(point, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    u = b[:, :2] - a[:, :2]
    v = c[:, :2] - a[:, :2]
    den = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = np.abs(den) > 1e-12
    p = np.zeros(len(triangles), dtype=float)
    q = np.zeros(len(triangles), dtype=float)
    wx = point[0] - a[:, 0]
    wy = point[1] - a[:, 1]
    p[valid] = (wx[valid] * v[valid, 1] - wy[valid] * v[valid, 0]) / den[valid]
    q[valid] = (u[valid, 0] * wy[valid] - u[valid, 1] * wx[valid]) / den[valid]
    w = np.clip(p, 0.0, 1.0)
    s = np.clip(q, 0.0, 1.0)
    total = w + s
    over = total > 1.0
    w[over] /= total[over]
    s[over] /= total[over]
    closest = (1.0 - w - s)[:, None] * a + w[:, None] * b + s[:, None] * c
    return closest, valid


def _thigh_surface_query(vertices, faces, point, *, max_distance_m=0.08):
    """Query the posed thigh surface under/around one palm center (furniture metres)."""
    vertices = np.asarray(vertices, dtype=float)
    point = np.asarray(point, dtype=float)
    triangles = vertices[np.asarray(faces, dtype=np.int64)]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(cross, axis=1)
    keep = np.isfinite(cross).all(axis=1) & (length > 1e-12)
    empty = {
        "surface_point_m": None, "surface_normal": None, "tangent_1": None,
        "tangent_2": None, "normal_gap_m": None, "vertical_gap_mm": None,
        "valid_surface": False, "projection_inside": False, "distance_m": None,
    }
    if not bool(keep.any()):
        return empty
    triangles = triangles[keep]
    normals = cross[keep] / length[keep, None]
    thigh_center = triangles.reshape(-1, 3).mean(axis=0)
    centers = triangles.mean(axis=1)
    outward = centers - thigh_center
    flip = np.einsum("ij,ij->i", normals, outward) < 0.0
    normals[flip] *= -1.0
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    u = b - a
    v = c - a
    den = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    wx = point[0] - a[:, 0]
    wy = point[1] - a[:, 1]
    valid_den = np.abs(den) > 1e-12
    bary_p = np.zeros(len(triangles), dtype=float)
    bary_q = np.zeros(len(triangles), dtype=float)
    bary_p[valid_den] = (wx[valid_den] * v[valid_den, 1] - wy[valid_den] * v[valid_den, 0]) / den[valid_den]
    bary_q[valid_den] = (u[valid_den, 0] * wy[valid_den] - u[valid_den, 1] * wx[valid_den]) / den[valid_den]
    inside = valid_den & (bary_p >= -1e-6) & (bary_q >= -1e-6) & (bary_p + bary_q <= 1.0 + 1e-6)
    if bool(inside.any()):
        ids = np.flatnonzero(inside)
        z_values = a[ids, 2] + bary_p[ids] * u[ids, 2] + bary_q[ids] * v[ids, 2]
        best = int(ids[np.argmax(z_values)])
        surface_point = np.array([point[0], point[1], float(np.max(z_values))], dtype=float)
        projection_inside = True
        vertical_gap_mm = float((point[2] - surface_point[2]) * 1000.0)
        distance_m = float(np.linalg.norm(point - surface_point))
    else:
        closest, ok = _closest_points_on_triangles(point, triangles)
        distances = np.linalg.norm(closest - point[None, :], axis=1)
        distances[~ok] = np.inf
        if not np.isfinite(distances).any():
            return empty
        best = int(np.argmin(distances))
        surface_point = closest[best]
        projection_inside = False
        vertical_gap_mm = None
        distance_m = float(distances[best])
    normal = normals[best]
    tangent = None
    for edge in (triangles[best, 1] - triangles[best, 0],
                 triangles[best, 2] - triangles[best, 1],
                 triangles[best, 0] - triangles[best, 2]):
        projected = edge - float(np.dot(edge, normal)) * normal
        norm = float(np.linalg.norm(projected))
        if norm > 1e-8:
            tangent = projected / norm
            break
    if tangent is None:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        tangent = fallback - np.dot(fallback, normal) * normal
        tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    tangent_1 = tangent
    tangent_2 = np.cross(normal, tangent_1)
    normal_gap_m = float(np.dot(point - surface_point, normal))
    valid_surface = bool(distance_m <= max_distance_m and np.isfinite(surface_point).all()
                         and np.isfinite(normal).all())
    return {
        "surface_point_m": surface_point.tolist(),
        "surface_normal": normal.tolist(),
        "tangent_1": tangent_1.tolist(),
        "tangent_2": tangent_2.tolist(),
        "normal_gap_m": normal_gap_m,
        "vertical_gap_mm": vertical_gap_mm,
        "valid_surface": valid_surface,
        "projection_inside": projection_inside,
        "distance_m": distance_m,
    }


def _unit(vector, fallback=None):
    vector = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 1e-9:
        return None if fallback is None else np.asarray(fallback, dtype=float)
    return vector / length


def _local_surface_refinement_trials(model, geometry, q, t, anchor_q, anchor_j, route, i, large,
                                     detail, best_hand, limit, *, trial_surface=None, policy=None):
    """Course-5.1 local thigh-surface wrist/elbow joint IK candidates."""
    if limit <= 0 or route[i] != 1:
        return []
    # Preserve the Course-5 world-Z candidates as a fallback ordering so that
    # adding local-surface IK never regresses a case the previous local repair solved.
    legacy_trials = _local_refinement_trials(
        model, geometry, q, t, anchor_q, anchor_j, route, i, large, detail, best_hand,
        limit, policy=None, trial_surface=trial_surface)
    side = SIDES[i]
    base_j, base_r = model.decoder.frames(q[None], t[None])
    target_original = q.new_tensor(detail["target_mm"]) / 1000.0
    rotation_vector = q.new_tensor(detail.get("world_wrist_rotation_vector_deg", [0.0, 0.0, 0.0])) * (math.pi / 180.0)
    base_frame = axis_angle_to_matrix(rotation_vector) @ base_r[0, 20 + i]
    base_swivel = float(detail.get("swivel_deg", 0.0))
    max_swivel = float(BOUNDS[large]["swivel_deg"])
    surface_tensor = trial_surface if trial_surface is not None else geometry.surface if hasattr(geometry, "surface") else None
    if surface_tensor is None:
        surface_tensor, _ = model.body(q, t)
    verts_np = surface_tensor.detach().cpu().numpy().astype(float)
    patch_ids = [np.asarray(ids.detach().cpu() if hasattr(ids, "detach") else ids, dtype=np.int64)
                 for ids in geometry.nomination_basis[i]]
    centers = np.stack([verts_np[ids].mean(axis=0) for ids in patch_ids], axis=0)
    thigh_faces = geometry.measure.thigh[side]
    surface_queries = [_thigh_surface_query(verts_np, thigh_faces, center) for center in centers]
    valid_queries = [row for row in surface_queries if row["valid_surface"]]
    surface_used = bool(valid_queries)
    if surface_used:
        normal = _unit(np.sum([row["surface_normal"] for row in valid_queries], axis=0),
                       [0.0, 0.0, 1.0])
        tangent_1 = _unit(valid_queries[0]["tangent_1"], [1.0, 0.0, 0.0])
        tangent_1 = _unit(tangent_1 - np.dot(tangent_1, normal) * normal, [1.0, 0.0, 0.0])
        tangent_2 = _unit(np.cross(normal, tangent_1), [0.0, 1.0, 0.0])
    else:
        normal = np.array([0.0, 0.0, 1.0])
        tangent_1 = np.array([1.0, 0.0, 0.0])
        tangent_2 = np.array([0.0, 1.0, 0.0])
    palm_heel, palm_radial, palm_ulnar = centers
    palm_normal = _unit(np.cross(palm_radial - palm_heel, palm_ulnar - palm_heel), [0.0, 0.0, 1.0])
    palm_long = _unit(palm_radial + palm_ulnar - 2.0 * palm_heel, [0.0, 1.0, 0.0])
    palm_lateral = _unit(palm_ulnar - palm_radial, [1.0, 0.0, 0.0])
    axes = []
    seen_axes = []

    def add_axis(label, vector):
        vector = _unit(vector)
        if vector is None:
            return
        if any(abs(float(np.dot(vector, previous))) > 0.995 for previous in seen_axes):
            return
        seen_axes.append(vector)
        axes.append((label, vector))

    add_axis("palm_long", palm_long)
    add_axis("palm_lateral", palm_lateral)
    add_axis("palm_normal", palm_normal)
    if surface_used:
        add_axis("surface_normal", normal)
        add_axis("surface_tangent_1", tangent_1)
        add_axis("surface_tangent_2", tangent_2)
    gaps = [g for g in best_hand.get("thigh_gap_mm", []) if g is not None]
    min_gap = min(gaps) if gaps else None
    penetration = float(best_hand.get("hand_thigh_penetration_mm", 0.0) or 0.0)
    self_pairs = best_hand.get("self_triangle_pairs", {}) or {}
    self_total = int(sum(self_pairs.values()))
    forearm_collision = any("forearm" in key or "torso" in key for key in self_pairs)
    furniture_collision = bool(best_hand.get("furniture_triangle_counts"))
    penetrates = bool(penetration > 0.2 or (min_gap is not None and min_gap < -0.1))
    floating = bool(min_gap is not None and min_gap > 10.0 and penetration <= 0.2)
    # Build non-Cartesian candidate specification list.
    specs = []
    seen_specs = set()

    swivel_specs = []

    def add_spec(dn_mm, du_mm, dv_mm, axis_label, angle_deg, swivel_delta_deg=0.0, target=None):
        axis_vec = None
        if axis_label:
            for label, vector in axes:
                if label == axis_label:
                    axis_vec = vector
                    break
            if axis_vec is None:
                return
        key = (round(dn_mm, 3), round(du_mm, 3), round(dv_mm, 3), axis_label or "",
               round(angle_deg, 2), round(swivel_delta_deg, 2))
        if key in seen_specs:
            return
        seen_specs.add(key)
        (specs if target is None else target).append({
            "dn_mm": dn_mm, "du_mm": du_mm, "dv_mm": dv_mm,
            "axis_label": axis_label, "axis": axis_vec,
            "angle_deg": angle_deg, "swivel_delta_deg": swivel_delta_deg})

    normal_sign = 1.0 if penetrates else (-1.0 if floating else 0.0)
    if penetrates:
        for offset in (0.5, 1.0, 2.0, 4.0, 8.0):
            add_spec(normal_sign * offset, 0.0, 0.0, None, 0.0)
    elif floating:
        for offset in (0.5, 1.0, 2.0, 4.0, 8.0):
            add_spec(-offset, 0.0, 0.0, None, 0.0)
    else:
        for offset in (0.5, 1.0, 2.0):
            add_spec(offset, 0.0, 0.0, None, 0.0)
            add_spec(-offset, 0.0, 0.0, None, 0.0)
    # Rotation-only candidates around palm and thigh axes.
    rotation_order = sorted(axes, key=lambda item: (
        0 if item[0].startswith("palm_") else 1 if item[0].startswith("surface_tangent") else 2))
    for label, _ in rotation_order:
        for angle in (4.0, -4.0, 6.0, -6.0, 8.0, -8.0, 2.0, -2.0):
            add_spec(0.0, 0.0, 0.0, label, angle)
    # Combined normal offsets + rotations (limited).
    normal_offsets = (normal_sign * value for value in (0.5, 1.0, 2.0, 4.0)) if normal_sign else (0.5, -0.5, 1.0, -1.0)
    for label, _ in rotation_order[:4]:
        for angle in (4.0, -4.0, 8.0, -8.0):
            for offset in normal_offsets:
                add_spec(offset, 0.0, 0.0, label, angle)
    # Tangential candidates, including toward the local surface support center.
    for tangent_label in ("surface_tangent_1", "surface_tangent_2"):
        if not surface_used:
            continue
        for amount in (2.0, -2.0, 4.0, -4.0, 8.0, -8.0):
            if tangent_label == "surface_tangent_1":
                add_spec(0.0, amount, 0.0, None, 0.0)
            else:
                add_spec(0.0, 0.0, amount, None, 0.0)
    if surface_used:
        support_center = np.mean([row["surface_point_m"] for row in valid_queries], axis=0)
        correction = support_center - np.mean(centers, axis=0)
        cu = float(np.dot(correction, tangent_1))
        cv = float(np.dot(correction, tangent_2))
        magnitude = float(np.hypot(cu, cv))
        if magnitude > 1e-6:
            unit_u, unit_v = cu / magnitude, cv / magnitude
            for amount in (2.0, 4.0, 8.0):
                add_spec(0.0, unit_u * amount, unit_v * amount, None, 0.0)
                add_spec(0.0, -unit_u * amount, -unit_v * amount, None, 0.0)
    # Small wrist rotations around surface normal and palm normal combined with small normal moves.
    for label in ("palm_normal", "surface_normal"):
        if any(item[0] == label for item in axes):
            for angle in (3.0, -3.0, 6.0, -6.0):
                add_spec(0.0, 0.0, 0.0, label, angle)
    # Elbow swivel joint candidates around leading wrist repairs (interleaved early).
    if policy is not None and getattr(policy, "elbow_joint_ik", False):
        chosen_bases = []
        for spec in specs:
            if spec["swivel_delta_deg"] != 0:
                continue
            if spec["axis_label"] and abs(spec["angle_deg"]) > 0:
                chosen_bases.append(spec)
                if len(chosen_bases) == 3:
                    break
        for spec in specs:
            if spec["swivel_delta_deg"] != 0 or spec["axis_label"]:
                continue
            chosen_bases.append(spec)
            if len(chosen_bases) == 5:
                break
        for base in chosen_bases:
            for delta in (4.0, -4.0, 8.0, -8.0, 2.0, -2.0, 6.0, -6.0,
                          12.0, -12.0, 16.0, -16.0):
                swivel = base_swivel + delta
                if abs(swivel) > max_swivel:
                    swivel = math.copysign(max_swivel, swivel)
                add_spec(base["dn_mm"], base["du_mm"], base["dv_mm"], base["axis_label"],
                         base["angle_deg"], swivel - base_swivel, target=swivel_specs)
        specs = specs[:4] + swivel_specs[:32] + specs[4:] + swivel_specs[32:]
    max_specs = max(int(limit) * 3, 120)
    specs = specs[:max_specs]
    target_positions = []
    target_frames = []
    details = []
    for spec in specs:
        offset = (spec["dn_mm"] * normal + spec["du_mm"] * tangent_1
                  + spec["dv_mm"] * tangent_2) / 1000.0
        position = target_original + q.new_tensor(offset, dtype=target_original.dtype)
        if spec["axis"] is not None and abs(spec["angle_deg"]) > 1e-9:
            axis_angle = q.new_tensor(spec["axis"] * math.radians(spec["angle_deg"]), dtype=q.dtype)
            delta_matrix = axis_angle_to_matrix(axis_angle)
            frame = delta_matrix @ base_frame
            rotation_delta = (spec["axis"] * spec["angle_deg"]).tolist()
        else:
            frame = base_frame
            rotation_delta = [0.0, 0.0, 0.0]
        swivel = float(base_swivel + spec["swivel_delta_deg"])
        swivel = float(max(-max_swivel, min(max_swivel, swivel)))
        target_positions.append(position)
        target_frames.append(frame)
        patch_gap_values = [row.get("normal_gap_m") for row in surface_queries]
        details.append({
            "target_mm": (position * 1000.0).tolist(),
            "swivel_deg": swivel,
            "world_wrist_rotation_vector_deg": detail.get("world_wrist_rotation_vector_deg", [0.0, 0.0, 0.0]),
            "local_refinement": True,
            "local_surface_used": surface_used,
            "wrist_offset_along_normal_mm": float(spec["dn_mm"]),
            "wrist_offset_tangent1_mm": float(spec["du_mm"]),
            "wrist_offset_tangent2_mm": float(spec["dv_mm"]),
            "wrist_rotation_axis": spec["axis_label"],
            "wrist_rotation_delta_deg": rotation_delta,
            "swivel_delta_deg": float(spec["swivel_delta_deg"]),
            "coarse_cad_penetration_mm": detail.get("coarse_cad_penetration_mm", 0.0),
            "coarse_torso_penetration_mm": detail.get("coarse_torso_penetration_mm", 0.0),
            "coarse_thigh_penetration_mm": detail.get("coarse_thigh_penetration_mm", 0.0),
            "coarse_second_palm_deficit_mm": detail.get("coarse_second_palm_deficit_mm"),
            "source_target_mm": detail.get("target_mm"),
            "local_surface_query": surface_queries,
            "local_surface_gap_mm": patch_gap_values,
            "local_surface_normal": normal.tolist(),
            "local_surface_tangent_1": tangent_1.tolist(),
            "local_surface_tangent_2": tangent_2.tolist(),
            "failure_context": {
                "penetration_mm": penetration, "min_gap_mm": min_gap,
                "self_pairs": self_total, "forearm_collision": forearm_collision,
                "furniture_collision": furniture_collision,
            },
        })
    if not specs:
        legacy_head = legacy_trials[:16]
        return (legacy_head + legacy_trials[16:])[:limit]
    positions = torch.stack(target_positions)
    frames = torch.stack(target_frames)
    arm_indices = list(ARM[i])
    results = []
    for start in range(0, len(specs), 40):
        end = min(len(specs), start + 40)
        n = end - start
        g = base_j[:, 20:22].expand(n, -1, -1).clone()
        fr = base_r[:, 20:22].expand(n, -1, -1, -1).clone()
        g[:, i] = positions[start:end]
        fr[:, i] = frames[start:end]
        s = torch.zeros((n, 2), dtype=q.dtype, device=q.device)
        s[:, i] = q.new_tensor([math.radians(details[start + k]["swivel_deg"]) for k in range(n)])
        active = torch.zeros((n, 2), dtype=torch.bool, device=q.device)
        active[:, i] = True
        solved, _, actual = model.decoder.solve(q[None].expand(n, -1, -1), base_j.expand(n, -1, -1),
                                                base_r.expand(n, -1, -1, -1), g, fr, s, active)
        angle = _angle_delta(anchor_q[arm_indices], solved[:, arm_indices])
        wrist_motion = (actual[:, i] - anchor_j[20 + i]).norm(dim=-1)
        wrist_error = (actual[:, i] - positions[start:end]).norm(dim=-1)
        ok = ((angle.amax(dim=-1) <= BOUNDS[large]["angles_deg"])
              & (wrist_motion <= BOUNDS[large]["wrist_mm"] * 0.001)
              & (wrist_error < (0.0025 if large else 0.0015)))
        for k in ok.nonzero().flatten().tolist():
            row = dict(details[start + k])
            row["wrist_delta_mm"] = float(wrist_motion[k] * 1000.0)
            row["shoulder_elbow_wrist_delta_deg"] = angle[k].tolist()
            results.append((0.0, solved[k], row))
            if len(results) >= limit:
                break
        if len(results) >= limit:
            break
    merged = legacy_trials[:16] + results + legacy_trials[16:]
    return merged[:limit]


def _local_refinement_trials(model, geometry, q, t, anchor_q, anchor_j, route, i, large,
                             detail, best_hand, limit, *, policy=None, trial_surface=None):
    """Bounded wrist offset/rotation repair around a near-miss thigh candidate."""
    if limit <= 0 or route[i] != 1:
        return []
    if policy is not None and getattr(policy, "local_thigh_ik", False):
        return _local_surface_refinement_trials(
            model, geometry, q, t, anchor_q, anchor_j, route, i, large,
            detail, best_hand, limit, trial_surface=trial_surface, policy=policy)
    base_j, base_r = model.decoder.frames(q[None], t[None])
    target = q.new_tensor(detail["target_mm"]) / 1000.0
    rotation_vector = q.new_tensor(detail.get("world_wrist_rotation_vector_deg", [0.0, 0.0, 0.0])) * (math.pi / 180.0)
    base_frame = axis_angle_to_matrix(rotation_vector) @ base_r[0, 20 + i]
    swivel = float(detail.get("swivel_deg", 0.0))
    penetration = float(best_hand.get("hand_thigh_penetration_mm", 0.0) or 0.0)
    self_pairs = sum(best_hand.get("self_triangle_pairs", {}).values())
    gaps = [gap for gap in best_hand.get("thigh_gap_mm", []) if gap is not None]
    direction = 1.0
    if (not best_hand.get("contact") and gaps and min(gaps) > 8.0
            and penetration <= 0.2 and self_pairs == 0):
        direction = -1.0
    if penetration > 0.2 or self_pairs > 0:
        offsets_mm = (1.0, 2.0, 4.0, 8.0, 0.5, 0.0)
    else:
        offsets_mm = (0.0, 1.0, 2.0, 4.0, 8.0, 0.5)
    rotations = [(0.0, 0.0, 0.0), (0.0, -6.0, 0.0), (0.0, 6.0, 0.0),
                 (0.0, 0.0, -3.0), (0.0, 0.0, 3.0), (0.0, -3.0, 0.0), (0.0, 3.0, 0.0),
                 (0.0, 0.0, -6.0), (0.0, 0.0, 6.0), (-3.0, 0.0, 0.0), (3.0, 0.0, 0.0),
                 (-6.0, 0.0, 0.0), (6.0, 0.0, 0.0)]
    specs = []
    seen_specs = set()
    for rotation in rotations:
        for offset in offsets_mm:
            key = (round(offset, 4), tuple(round(x, 2) for x in rotation))
            if key in seen_specs:
                continue
            seen_specs.add(key)
            specs.append((offset, rotation))
    target_positions = []
    target_frames = []
    details = []
    for offset, rotation in specs:
        position = target + q.new_tensor([0.0, 0.0, direction * offset / 1000.0])
        delta = axis_angle_to_matrix(q.new_tensor(rotation) * (math.pi / 180.0))
        target_positions.append(position)
        target_frames.append(delta @ base_frame)
        details.append({
            "target_mm": (position * 1000.0).tolist(),
            "swivel_deg": swivel,
            "world_wrist_rotation_vector_deg": list(detail.get("world_wrist_rotation_vector_deg", [0.0, 0.0, 0.0])),
            "local_refinement": True,
            "wrist_offset_along_z_mm": direction * offset,
            "wrist_rotation_delta_deg": list(rotation),
            "coarse_cad_penetration_mm": detail.get("coarse_cad_penetration_mm", 0.0),
            "coarse_torso_penetration_mm": detail.get("coarse_torso_penetration_mm", 0.0),
            "coarse_thigh_penetration_mm": detail.get("coarse_thigh_penetration_mm", 0.0),
            "coarse_second_palm_deficit_mm": detail.get("coarse_second_palm_deficit_mm"),
            "source_target_mm": detail.get("target_mm"),
        })
    positions = torch.stack(target_positions)
    frames = torch.stack(target_frames)
    swivel_radians = float(swivel) * math.pi / 180.0
    arm_indices = list(ARM[i])
    results = []
    for start in range(0, len(specs), 40):
        end = min(len(specs), start + 40)
        n = end - start
        g = base_j[:, 20:22].expand(n, -1, -1).clone()
        fr = base_r[:, 20:22].expand(n, -1, -1, -1).clone()
        g[:, i] = positions[start:end]
        fr[:, i] = frames[start:end]
        s = torch.zeros((n, 2), dtype=q.dtype, device=q.device)
        s[:, i] = swivel_radians
        active = torch.zeros((n, 2), dtype=torch.bool, device=q.device)
        active[:, i] = True
        solved, _, actual = model.decoder.solve(q[None].expand(n, -1, -1), base_j.expand(n, -1, -1),
                                                base_r.expand(n, -1, -1, -1), g, fr, s, active)
        angle = _angle_delta(anchor_q[arm_indices], solved[:, arm_indices])
        wrist_motion = (actual[:, i] - anchor_j[20 + i]).norm(dim=-1)
        wrist_error = (actual[:, i] - positions[start:end]).norm(dim=-1)
        ok = ((angle.amax(dim=-1) <= BOUNDS[large]["angles_deg"])
              & (wrist_motion <= BOUNDS[large]["wrist_mm"] * 0.001)
              & (wrist_error < (0.0025 if large else 0.0015)))
        for k in ok.nonzero().flatten().tolist():
            row = dict(details[start + k])
            row["wrist_delta_mm"] = float(wrist_motion[k] * 1000.0)
            row["shoulder_elbow_wrist_delta_deg"] = angle[k].tolist()
            results.append((0.0, solved[k], row))
            if len(results) >= limit:
                return results
    return results


def _box_min_distance_m(points, box):
    points = np.asarray(points, dtype=float)
    low, high = np.asarray(box["min"], dtype=float), np.asarray(box["max"], dtype=float)
    center = (low + high) * 0.5
    delta = np.abs(points - center) - (high - low) * 0.5
    distance = np.linalg.norm(np.maximum(delta, 0.0), axis=-1) + np.minimum(delta.max(axis=-1), 0.0)
    return float(distance.min())


def _select_obstacle_and_direction(verts_np, geometry, side, boxes, hit_names, route_state):
    """Choose nearest relevant obstacle and a horizontal contact-tangent escape direction."""
    regions = geometry.regions
    forearm_points = verts_np[np.unique(np.asarray(regions[side + "_forearm"], dtype=int))]
    hand_points = verts_np[np.unique(np.asarray(regions[side + "_hand"], dtype=int))]
    arm_points = np.r_[forearm_points, hand_points]
    hit_names = set(hit_names or {})
    box_rows = []
    for box in boxes:
        distance = _box_min_distance_m(arm_points, box)
        priority = 0 if box["name"] in hit_names else 1
        if priority == 0 or distance <= 0.010:
            box_rows.append((priority, distance, box["name"], box))
    if not box_rows:
        return None
    box_rows.sort(key=lambda row: (row[0], row[1], row[2]))
    _, nearest_distance, box_name, box = box_rows[0]
    low, high = np.asarray(box["min"], dtype=float), np.asarray(box["max"], dtype=float)
    box_center = (low + high) * 0.5
    forearm_centroid = forearm_points.mean(axis=0)
    away = forearm_centroid - box_center
    if route_state == 1:
        patch_ids = [np.asarray(ids.detach().cpu() if hasattr(ids, "detach") else ids, dtype=np.int64)
                     for ids in geometry.nomination_basis[int(SIDES.index(side))]]
        centers = np.stack([verts_np[ids].mean(axis=0) for ids in patch_ids], axis=0)
        thigh_faces = geometry.measure.thigh[side]
        queries = [_thigh_surface_query(verts_np, thigh_faces, center) for center in centers]
        valid_q = [row for row in queries if row["valid_surface"]]
        if valid_q:
            normal = _unit(np.sum([row["surface_normal"] for row in valid_q], axis=0),
                           [0.0, 0.0, 1.0])
            away_plane = away - np.dot(away, normal) * normal
            if np.linalg.norm(away_plane) > 1e-6:
                away = away_plane
    away = np.array([away[0], away[1], 0.0], dtype=float)
    away_norm = float(np.linalg.norm(away))
    if not np.isfinite(away_norm) or away_norm <= 1e-7:
        away = forearm_centroid[[0, 1]] - box_center[[0, 1]]
        away = np.array([away[0], away[1], 0.0]) if np.linalg.norm(away) > 1e-7 else np.array(
            [1.0 if side == "left" else -1.0, 0.0, 0.0])
        away_norm = float(np.linalg.norm(away))
    away = away / away_norm
    return {
        "box_name": box_name, "box": box, "distance_m": nearest_distance,
        "direction": away, "box_rows": box_rows,
    }


def _obstacle_aware_trials(model, geometry, q, t, anchor_q, anchor_j, route, i, large,
                           seed_detail, best_hand, limit, *, asset, policy=None,
                           trial_surface=None):
    """Contact-preserving local wrist/swivel trials away from nearby furniture."""
    if limit <= 0 or route[i] not in (0, 1):
        return [], {}
    side = SIDES[i]
    status = STATE_NAMES[route[i]]
    surface_tensor = trial_surface if trial_surface is not None else model.body(q, t)[0]
    verts_np = surface_tensor.detach().cpu().numpy().astype(float)
    boxes = asset.get("collision_boxes", []) if asset else []
    if not boxes:
        return [], {"reason": "no_obstacle_geometry"}
    hit_names = set((best_hand or {}).get("furniture_triangle_counts", {}) or {})
    selected = _select_obstacle_and_direction(verts_np, geometry, side, boxes, hit_names, route[i])
    if selected is None:
        return [], {"reason": "no_near_obstacle"}
    box_name, box = selected["box_name"], selected["box"]
    nearest_distance = selected["distance_m"]
    away = selected["direction"]
    box_rows = selected["box_rows"]
    base_j, base_r = model.decoder.frames(q[None], t[None])
    target_original = q.new_tensor(seed_detail["target_mm"]) / 1000.0
    rotation_vector = q.new_tensor(seed_detail.get(
        "world_wrist_rotation_vector_deg", [0.0, 0.0, 0.0])) * (math.pi / 180.0)
    base_frame = axis_angle_to_matrix(rotation_vector) @ base_r[0, 20 + i]
    max_swivel = float(BOUNDS[large]["swivel_deg"])
    base_swivel = float(seed_detail.get("swivel_deg", 0.0))
    swivel_values = []
    base_candidates = [0.0, 2.0, -2.0, 6.0, -6.0, 10.0, -10.0, 14.0, -14.0,
                       18.0, -18.0, 22.0, -22.0, base_swivel]
    if large:
        base_candidates.extend([30.0, -30.0, 40.0, -40.0])
    for value in base_candidates:
        value = float(max(-max_swivel, min(max_swivel, value)))
        key = round(value, 2)
        if key not in {round(x, 2) for x in swivel_values}:
            swivel_values.append(value)
    offsets_mm = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
    specs = []
    for offset_mm in offsets_mm:
        target_pos = target_original + q.new_tensor(away * (offset_mm / 1000.0),
                                                    dtype=target_original.dtype)
        for swivel_deg in swivel_values:
            specs.append((offset_mm, target_pos, math.radians(swivel_deg), swivel_deg))
    if not specs:
        return [], {}
    target = torch.stack([spec[1] for spec in specs])
    frames = base_frame.unsqueeze(0).expand(len(specs), -1, -1)
    arm_indices = list(ARM[i])
    results = []
    for start in range(0, len(specs), 40):
        end = min(len(specs), start + 40)
        n = end - start
        g = base_j[:, 20:22].expand(n, -1, -1).clone()
        fr = base_r[:, 20:22].expand(n, -1, -1, -1).clone()
        g[:, i] = target[start:end]
        fr[:, i] = frames[start:end]
        s = torch.zeros((n, 2), dtype=q.dtype, device=q.device)
        s[:, i] = q.new_tensor([spec[2] for spec in specs[start:end]])
        active = torch.zeros((n, 2), dtype=torch.bool, device=q.device)
        active[:, i] = True
        solved, _, actual = model.decoder.solve(q[None].expand(n, -1, -1),
                                                base_j.expand(n, -1, -1),
                                                base_r.expand(n, -1, -1, -1),
                                                g, fr, s, active)
        angle = _angle_delta(anchor_q[arm_indices], solved[:, arm_indices])
        wrist_motion = (actual[:, i] - anchor_j[20 + i]).norm(dim=-1)
        wrist_error = (actual[:, i] - target[start:end]).norm(dim=-1)
        ok = ((angle.amax(dim=-1) <= BOUNDS[large]["angles_deg"])
              & (wrist_motion <= BOUNDS[large]["wrist_mm"] * 0.001)
              & (wrist_error < (0.0025 if large else 0.0015)))
        for k in ok.nonzero().flatten().tolist():
            offset_mm, target_pos, swivel_rad, swivel_deg = specs[start + k]
            detail = {
                "target_mm": (target_pos * 1000.0).tolist(),
                "swivel_deg": swivel_deg,
                "world_wrist_rotation_vector_deg": list(
                    seed_detail.get("world_wrist_rotation_vector_deg", [0.0, 0.0, 0.0])),
                "obstacle_aware": True,
                "obstacle_box": box_name,
                "obstacle_direction": away.tolist(),
                "obstacle_offset_mm": float(offset_mm),
                "obstacle_min_distance_mm": float(nearest_distance * 1000.0),
                "target_contact_state": status,
                "target_surface": ("armrest_" + side if route[i] == 0 else "thigh_surface"),
                "obstacle_geometry": [row[2] for row in box_rows],
                "wrist_delta_mm": float(wrist_motion[k] * 1000.0),
                "shoulder_elbow_wrist_delta_deg": angle[k].tolist(),
                "source_target_mm": list(seed_detail.get("target_mm", [])),
                "obstacle_swivel_rad": float(swivel_rad),
                "coarse_cad_penetration_mm": seed_detail.get("coarse_cad_penetration_mm", 0.0),
                "coarse_torso_penetration_mm": seed_detail.get("coarse_torso_penetration_mm", 0.0),
                "coarse_thigh_penetration_mm": seed_detail.get("coarse_thigh_penetration_mm", 0.0),
                "coarse_second_palm_deficit_mm": seed_detail.get("coarse_second_palm_deficit_mm"),
            }
            results.append((0.0, solved[k], detail))
            if len(results) >= limit:
                return results, {"box": box_name, "distance_mm": nearest_distance * 1000.0,
                                 "direction": away.tolist(), "generated": len(results)}
    return results, {"box": box_name, "distance_mm": nearest_distance * 1000.0,
                     "direction": away.tolist(), "generated": len(results)}


@torch.inference_mode()
def refine_upper(model, pose, translation, asset, evidence, route, *, large=False,
                 anchor_pose=None, anchor_translation=None, policy=None,
                 budgets=None, branch="upper", gate_sides=None, branch_cap=None):
    """Refine only requested contact arms. Route always comes from frozen v1."""
    policy = resolve_policy(policy)
    route = [int(state) for state in route]
    if (len(route) != 2 or any(x not in (0, 1, 2) for x in route) or
            pose.shape != (55, 3) or translation.shape != (3,)):
        raise ValueError("Expected one SMPL-X pose, metric translation and two fixed gate states")
    if not bool(torch.isfinite(pose).all()) or not bool(torch.isfinite(translation).all()):
        raise ValueError("Refine upper received nonfinite pose or translation")
    if route == [2, 2] or any(side not in asset.get("armrests", {}) for side in SIDES):
        return pose, dict(route=route, applied=False, reason="no_active_supported_arm",
                          policy=policy.to_dict())
    geometry = _geometry(model)
    semantic = bool(policy.semantic_contact)
    contact_key = "semantic_contact" if semantic else "contact"
    q = pose.clone()
    before, surface, joints = geometry.profile(q, translation, asset, route, semantic=semantic)
    reference_pose = pose if anchor_pose is None else anchor_pose
    if anchor_pose is None and anchor_translation is None:
        initial_joints = joints
    else:
        reference_t = translation if anchor_translation is None else anchor_translation
        _, initial_joints = model.body(reference_pose, reference_t, mesh=False)
    base = before
    report = []
    adaptive = bool(policy.adaptive_upper_search)
    for i, side in enumerate(SIDES):
        side_budget = budgets.get(side) if budgets else None
        state = base["hands"][side]
        if route[i] == 2 or (state.get(contact_key) and state.get("all_clear")):
            obstacle_names = [box["name"] for box in asset.get("collision_boxes", [])]
            report.append(dict(
                branch=branch, side=side, target_state=STATE_NAMES[route[i]], applied=False,
                reason="free_or_already_valid", geometry_candidates=0, ik_trials=0,
                motion_feasible=0, unique_candidates=0, exact_checked=0, exact_tried=0,
                first_feasible_rank=None,
                first_accepted_rank=None,
                contact_patch_count=int(state.get("thigh_patches", 0) or 0),
                strict_two_patch_support=bool(state.get("strict_two_patch_support", False)),
                semantic_contact=bool(state.get("semantic_contact", False)),
                semantic_contact_policy=semantic,
                thigh_gap_mm=state.get("thigh_gap_mm"),
                thigh_contact=state.get("thigh_contact"),
                penetration_mm=float(state.get("hand_thigh_penetration_mm", 0.0) or 0.0),
                self_intersection_count=int(sum(state.get("self_triangle_pairs", {}).values())),
                rejection_reason=None, rejection_counts={}, exact_search_budget=0,
                budget_exhausted=False, early_stop_reason="already_supported_or_free",
                fixed_wrist_swivel_checked=0,
                target_contact_state=STATE_NAMES[route[i]],
                target_surface=("armrest_" + side if route[i] == 0 else
                                ("thigh_surface" if route[i] == 1 else None)),
                obstacle_geometry=obstacle_names, obstacle_geometry_count=len(obstacle_names),
                obstacle_aware_candidates_generated=0, obstacle_aware_checked=0,
                obstacle_aware_accepted=0,
                free_hand_protected=bool(route[i] == 2),
                free_hand_collision=bool(route[i] == 2 and (
                    not state.get("all_clear") or state.get("furniture_triangle_counts")
                    or state.get("self_triangle_pairs"))),
                free_hand_collision_components=(dict(state.get("furniture_triangle_counts") or {})
                                                if route[i] == 2 else {}),
                free_hand_self_pairs=(dict(state.get("self_triangle_pairs") or {})
                                      if route[i] == 2 else {}),
                candidate_counters={"contact_valid": int(bool(state.get(contact_key))),
                                    "collision_free": int(not any(state.get("furniture_triangle_counts", {}).values())),
                                    "self_clear": int(not state.get("self_triangle_pairs")),
                                    "full_guard_pass": 0, "accepted": 0},
            ))
            continue
        simple = None
        budget_call_start = (side_budget.unique_exact_candidates
                             if side_budget is not None else 0)
        swivel_branch = f"{branch}:{side}:fixed_swivel"
        legacy_trigger = route[i] == 1 and state["furniture_triangle_counts"] and state["contact_legacy"]
        joint_trigger = bool(policy.elbow_joint_ik and route[i] in (0, 1)
                             and state.get(contact_key) and not state.get("all_clear"))
        if legacy_trigger or joint_trigger:
            clean = _fixed_wrist_swivel(model, geometry, q, translation, asset, route, i, base,
                                         policy=policy, large=large, budget=side_budget,
                                         branch=swivel_branch)
            swivel_checked = (int(side_budget.branch_unique.get(swivel_branch, 0))
                              if side_budget is not None else
                              (int(clean[-1].get("exact_trials", 0)) if clean is not None else 0))
            if clean is not None:
                q, base, surface, joints, simple = clean
                hand_after = base["hands"][side]
                if hand_after.get(contact_key) and hand_after.get("all_clear"):
                    hand_final = base["hands"][side]
                    entry = dict(simple)
                    entry.update(dict(
                        branch=branch, side=side, target_state=STATE_NAMES[route[i]], applied=True,
                        reason=None, geometry_candidates=0, ik_trials=0, motion_feasible=0,
                        unique_candidates=0, exact_checked=swivel_checked, exact_tried=swivel_checked,
                        first_feasible_rank=1, first_accepted_rank=1,
                        contact_patch_count=int(hand_final.get("thigh_patches", 0) or 0),
                        strict_two_patch_support=bool(hand_final.get("strict_two_patch_support", False)),
                        semantic_contact=bool(hand_final.get("semantic_contact", False)),
                        semantic_contact_policy=semantic,
                        thigh_gap_mm=hand_final.get("thigh_gap_mm"),
                        thigh_contact=hand_final.get("thigh_contact"),
                        penetration_mm=float(hand_final.get("hand_thigh_penetration_mm", 0.0) or 0.0),
                        self_intersection_count=int(sum(hand_final.get("self_triangle_pairs", {}).values())),
                        rejection_reason=None, rejection_counts={},
                        exact_search_budget=swivel_checked, budget_exhausted=False,
                        early_stop_reason="fixed_wrist_swivel_accepted",
                        fixed_wrist_swivel_checked=swivel_checked,
                    ))
                    report.append(entry)
                    continue
        else:
            swivel_checked = 0
        max_candidates = max(policy.upper_exact_budgets) if adaptive else 5
        seen_limit = 200 if adaptive else 41
        trials, search = _solve_ranked(model, geometry, q, translation, surface, joints, asset, evidence,
                                       route, i, large, reference_pose, initial_joints,
                                       max_candidates=max_candidates, seen_limit=seen_limit)
        obstacle_generated = 0
        obstacle_info = {}
        if getattr(policy, "obstacle_aware_upper", False) and route[i] in (0, 1):
            if trials:
                obstacle_seed = trials[0][2]
            else:
                # An obstacle repair may be the only available path when the
                # ordinary placement enumeration is empty. Seed from the
                # current wrist and preserve target/obstacle separation.
                wrist_joints, _ = model.decoder.frames(q[None], translation[None])
                obstacle_seed = {
                    "target_mm": (wrist_joints[0, 20 + i].detach().cpu().double() * 1000.0).tolist(),
                    "swivel_deg": 0.0,
                    "world_wrist_rotation_vector_deg": [0.0, 0.0, 0.0],
                }
            obstacle_trials, obstacle_info = _obstacle_aware_trials(
                model, geometry, q, translation, reference_pose, initial_joints, route, i, large,
                obstacle_seed, state, 96, asset=asset, policy=policy, trial_surface=surface)
            if obstacle_trials:
                obstacle_generated = len(obstacle_trials)
                # Append after ordinary candidates so obstacle repair never
                # displaces the baseline contact-repair ordering or budget.
                trials = trials + obstacle_trials
                search = dict(search)
                search["obstacle_aware_candidates_generated"] = obstacle_generated
                search["obstacle_aware_detail"] = obstacle_info
                search["unique_candidate_count"] = int(search.get("unique_candidate_count", 0)) + obstacle_generated
        evidence_info = _real_contact_evidence(evidence, i, route[i], gate_sides, side, state)
        if policy.staged_budget:
            exact_limit = min(_stage_caps(evidence_info, policy), max(policy.upper_exact_budgets))
        else:
            exact_limit = _adaptive_exact_limit(len(trials), policy, route[i] != 2)
        if side_budget is not None:
            remaining_budget = max(0, side_budget.max_unique - side_budget.unique_exact_candidates)
            exact_limit = min(exact_limit, remaining_budget)
            if branch_cap is not None:
                used_in_call = side_budget.unique_exact_candidates - budget_call_start
                cap_value = branch_cap.get(side, 0) if isinstance(branch_cap, dict) else branch_cap
                exact_limit = min(exact_limit, max(0, int(cap_value) - used_in_call))
        exact_begin = perf_counter()
        rejected = {}
        row = dict(branch=branch, side=side, target_state=STATE_NAMES[route[i]],
                   applied=simple is not None, proposals=search["ik_trials"],
                   motion_feasible=search["bounded_trials"], exact_tried=0, rejected=rejected,
                   fixed_wrist_swivel=simple, fixed_wrist_swivel_checked=swivel_checked,
                   search=search,
                   geometry_candidates=search["geometry_candidates"],
                   ik_trials=search["ik_trials"],
                   unique_candidates=search["unique_candidate_count"],
                   proxy_ranked_count=search["proxy_ranked_count"],
                   exact_search_budget=exact_limit,
                   exact_budgets=list(policy.upper_exact_budgets) if adaptive else [5],
                   local_refinement_checked=0, first_feasible_rank=None, first_accepted_rank=None,
                   ordinary_exact_checked=0, local_exact_checked=0,
                   duplicate_exact_attempts=0, ordinary_duplicate_attempts=0,
                   local_duplicate_attempts=0, ordinary_candidates_consumed=0,
                   local_candidates_consumed=0, local_refinement_applied=False,
                   accepted_via_local=False, local_seed_sources=[],
                   stage_budget_log=[], budget_plan=list(getattr(policy, "local_stage_plan", ()) or ()),
                   contact_evidence=evidence_info, semantic_contact_policy=semantic,
                   budget_exhausted=False, early_stop_reason=None,
                   local_refinement_candidates=0,
                   target_contact_state=STATE_NAMES[route[i]],
                   target_surface=("armrest_" + side if route[i] == 0 else "thigh_surface"),
                   obstacle_geometry=[box["name"] for box in asset.get("collision_boxes", [])],
                   obstacle_geometry_count=len(asset.get("collision_boxes", [])),
                   obstacle_aware_candidates_generated=obstacle_generated,
                   obstacle_aware_checked=0, obstacle_aware_accepted=0,
                   obstacle_aware_detail=obstacle_info)
        counters = Counter()
        checked_keys = set()
        state_runtime = {
            "done": False, "first_rank": None, "first_accepted": None, "first_feasible": None,
            "best_variation": None, "best_by_key": {}, "rejected_records": [], "q": q, "base": base,
            "surface": surface, "joints": joints, "early_stop_reason": None,
            "budget_exhausted": False, "local_seeds": None, "accepted_via_local": False,
            "v3_local_cache": {}, "v3_seed_order": [],
        }

        def candidate_key(trial):
            return np.round(trial.detach().cpu().numpy().astype(np.float64), 5).tobytes()

        def attempt(trial, detail, *, local=False):
            if state_runtime["done"] or row["exact_tried"] >= exact_limit:
                if row["exact_tried"] >= exact_limit:
                    state_runtime["early_stop_reason"] = (
                        "budget_exhausted" if state_runtime["budget_exhausted"] else "exact_limit")
                return False
            probe_branch = branch + (":local" if local else "")
            if side_budget is not None:
                status = side_budget.try_register(trial, translation, side, probe_branch)
                if status == "duplicate":
                    row["duplicate_exact_attempts"] += 1
                    if local:
                        row["local_duplicate_attempts"] += 1
                    else:
                        row["ordinary_duplicate_attempts"] += 1
                    return False
                if status == "exhausted":
                    state_runtime["budget_exhausted"] = True
                    state_runtime["early_stop_reason"] = "budget_exhausted"
                    return False
            else:
                key = candidate_key(trial)
                if adaptive and key in checked_keys:
                    row["duplicate_exact_attempts"] += 1
                    if local:
                        row["local_duplicate_attempts"] += 1
                    else:
                        row["ordinary_duplicate_attempts"] += 1
                    return False
                checked_keys.add(key)
            probe = _exact_probe(model, geometry, state_runtime["base"], trial, translation, asset,
                                 route, i, policy=policy)
            row["exact_tried"] += 1
            if detail.get("obstacle_aware"):
                row["obstacle_aware_checked"] = int(row.get("obstacle_aware_checked", 0)) + 1
            if local:
                row["local_refinement_checked"] += 1
                row["local_exact_checked"] += 1
            else:
                row["ordinary_exact_checked"] += 1
            hand = probe["hand"]
            if hand.get(contact_key):
                counters["contact_valid"] += 1
            if not any(hand["furniture_triangle_counts"].values()):
                counters["collision_free"] += 1
            if not hand["self_triangle_pairs"]:
                counters["self_clear"] += 1
            if probe.get("contact_feasible", probe["rejection_key"] is None):
                counters["contact_semantics_valid"] += 1
                if state_runtime["first_feasible"] is None:
                    state_runtime["first_feasible"] = row["exact_tried"]
                    row["first_feasible_rank"] = state_runtime["first_feasible"]
                    if side_budget is not None and side_budget.first_feasible_rank is None:
                        side_budget.first_feasible_rank = row["exact_tried"]
            if probe["rejection_key"] is not None:
                reason_key = probe["rejection_key"]
                rejected[reason_key] = rejected.get(reason_key, 0) + 1
                candidate_metric = probe["metric"]
                best = state_runtime["best_variation"]
                record = (candidate_metric, hand, detail, trial, reason_key, probe["surface"])
                if best is None or candidate_metric < best[0]:
                    state_runtime["best_variation"] = record
                by_key = state_runtime["best_by_key"]
                if reason_key not in by_key or candidate_metric < by_key[reason_key][0]:
                    by_key[reason_key] = record
                if len(state_runtime["rejected_records"]) < 160:
                    state_runtime["rejected_records"].append(record)
                return False
            counters["full_guard_pass"] += 1
            counters["accepted"] += 1
            state_runtime.update(done=True, first_rank=row["exact_tried"],
                                 first_accepted=row["exact_tried"], q=trial,
                                 base=probe["after"], surface=probe["refined_v"],
                                 joints=probe["refined_j"], early_stop_reason="accepted",
                                 accepted_via_local=bool(local))
            if side_budget is not None and side_budget.first_accepted_rank is None:
                side_budget.first_accepted_rank = row["exact_tried"]
            row.update(detail, applied=True)
            if detail.get("obstacle_aware"):
                row["obstacle_aware_accepted"] = int(row.get("obstacle_aware_accepted", 0)) + 1
            row["accepted_via_local"] = bool(local)
            if local:
                row["local_refinement_applied"] = True
            row["first_accepted_rank"] = state_runtime["first_accepted"]
            return True

        def run_trials(candidate_list, *, local=False, max_total=None):
            limit_here = exact_limit if max_total is None else min(exact_limit, int(max_total))
            for _, trial, detail in candidate_list:
                if state_runtime["done"] or row["exact_tried"] >= limit_here:
                    break
                if attempt(trial, detail, local=local):
                    return True
            return False

        def local_from_seeds(max_total):
            if state_runtime["done"] or state_runtime["best_variation"] is None:
                return
            if state_runtime["local_seeds"] is None:
                seeds = []
                for reason_key, item in sorted(state_runtime["best_by_key"].items(),
                                              key=lambda pair: pair[1][0]):
                    seeds.append((reason_key, item))
                    if len(seeds) == 3:
                        break
                if not seeds and state_runtime["best_variation"] is not None:
                    best = state_runtime["best_variation"]
                    seeds = [(best[4], best)]
                state_runtime["local_seeds"] = seeds
            seeds = state_runtime["local_seeds"]
            for reason_key, item in seeds:
                if state_runtime["done"] or row["exact_tried"] >= exact_limit:
                    break
                outer_limit = min(exact_limit, int(max_total)) if max_total is not None else exact_limit
                remaining_stage = outer_limit - row["exact_tried"]
                if remaining_stage <= 0:
                    break
                detail_seed = dict(item[2])
                detail_seed["failure_reason"] = reason_key
                local_trials = _local_refinement_trials(
                    model, geometry, state_runtime["q"], translation, reference_pose, initial_joints,
                    route, i, large, detail_seed, item[1], min(max(remaining_stage, 1), 120),
                    policy=policy, trial_surface=item[5] if len(item) > 5 else None)
                row["local_refinement_candidates"] += len(local_trials)
                if run_trials(local_trials, local=True, max_total=outer_limit):
                    return

        def _run_budgeted_slice(candidate_list, *, local, max_new_attempts, abs_limit):
            if max_new_attempts <= 0 or not candidate_list:
                return 0, 0
            start = row["exact_tried"]
            limit_here = min(exact_limit, int(abs_limit))
            consumed = 0
            for _, trial, detail in candidate_list:
                if (state_runtime["done"] or state_runtime["budget_exhausted"]
                        or row["exact_tried"] >= limit_here
                        or row["exact_tried"] - start >= max_new_attempts):
                    break
                accepted = attempt(trial, detail, local=local)
                consumed += 1
                if accepted:
                    break
                if state_runtime["budget_exhausted"]:
                    break
            return consumed, row["exact_tried"] - start

        def _v3_seed_metadata(stage_index, reason_key, item, category):
            detail = item[2]
            hand = item[1]
            return {
                "stage": int(stage_index),
                "failure_reason": reason_key,
                "failure_category": category,
                "metric": list(item[0]) if isinstance(item[0], tuple) else item[0],
                "target_mm": detail.get("target_mm"),
                "swivel_deg": detail.get("swivel_deg"),
                "world_wrist_rotation_vector_deg": detail.get("world_wrist_rotation_vector_deg"),
                "thigh_gap_mm": hand.get("thigh_gap_mm"),
                "seed_arm_pose_rad": item[3][list(ARM[i])].detach().cpu().tolist(),
                "seed_surface_available": len(item) > 5 and item[5] is not None,
            }

        def _v3_select_seeds(stage_index):
            records = list(state_runtime["rejected_records"])
            if not records and state_runtime["best_variation"] is not None:
                records = [state_runtime["best_variation"]]
            if not records:
                return []
            scored = []
            def key_for(reason, item):
                target = item[2].get("target_mm") or [0.0, 0.0, 0.0]
                return (reason, tuple(round(float(x), 2) for x in target[:3]),
                        round(float(item[2].get("swivel_deg", 0.0)), 2))
            def entry(item):
                reason = item[4]
                hand = item[1]
                category = _seed_failure_category(hand, reason)
                gaps = [round(float(g) / 5.0) for g in hand.get("thigh_gap_mm", []) if g is not None]
                contact_sig = (category, tuple(sorted(gaps)), int(hand.get("thigh_patches", 0) or 0))
                return (item[0], category, contact_sig, key_for(reason, item), reason, item)
            selected = []
            seen_keys, seen_cats, seen_sigs = set(), set(), set()
            # Preserve Course-5.1/Course-6 v2 seed order first (best per failure reason).
            for reason_key, item in sorted(state_runtime["best_by_key"].items(),
                                           key=lambda pair: pair[1][0]):
                e = entry(item)
                key = e[3]
                if key in seen_keys:
                    continue
                if len(selected) >= 3:
                    break
                seen_keys.add(key); seen_cats.add(e[1]); seen_sigs.add(e[2])
                selected.append((e[4], item, e[1]))
            for distinct_mode in (True, False):
                for metric, category, sig, key, reason, item in scored:
                    if len(selected) >= 4 or key in seen_keys:
                        continue
                    if distinct_mode and (category in seen_cats or sig in seen_sigs):
                        continue
                    seen_keys.add(key); seen_cats.add(category); seen_sigs.add(sig)
                    selected.append((reason, item, category))
            # Keep the three baseline seeds stable; refresh the diverse fourth slot each stage.
            previous = list(state_runtime.get("v3_seed_order") or [])
            if previous:
                kept = []
                seen_prev = set()
                for reason_key, item, category in previous[:3]:
                    key = key_for(reason_key, item)
                    if key not in seen_prev:
                        kept.append((reason_key, item, category)); seen_prev.add(key)
                for reason_key, item, category in selected:
                    if len(kept) >= 3:
                        break
                    key = key_for(reason_key, item)
                    if key not in seen_prev:
                        kept.append((reason_key, item, category)); seen_prev.add(key)
                extra = next(((reason_key, item, category) for reason_key, item, category in selected
                              if key_for(reason_key, item) not in seen_prev), None)
                if extra is None and len(previous) >= 4:
                    extra = previous[3]
                if extra is not None and len(kept) < 4:
                    kept.append(extra)
                selected = kept
            state_runtime["v3_seed_order"] = selected
            metadata = [_v3_seed_metadata(stage_index, reason, item, category)
                        for reason, item, category in selected]
            row["local_seed_sources"].append({"stage": stage_index + 1, "seeds": metadata})
            return selected

        if policy.staged_local_budget:
            plan = tuple(getattr(policy, "local_stage_plan", ()) or ((5, 0), (5, 2), (8, 4), (16, 8)))
            processed = 0
            cumulative = 0
            for stage_index, (ordinary_increment, local_increment) in enumerate(plan):
                ordinary_increment = max(0, int(ordinary_increment))
                local_increment = max(0, int(local_increment))
                cumulative += ordinary_increment + local_increment
                stage_abs_limit = min(cumulative, exact_limit)
                start_tried = row["exact_tried"]
                remaining_stage = max(0, stage_abs_limit - start_tried)
                stage_log = {
                    "stage": stage_index + 1,
                    "nominal_ordinary_increment": ordinary_increment,
                    "nominal_local_increment": local_increment,
                    "cumulative_stage_cap": cumulative,
                    "effective_stage_cap": stage_abs_limit,
                    "start_exact_tried": start_tried,
                    "ordinary_target": 0, "ordinary_attempted": 0,
                    "ordinary_candidates_consumed": 0,
                    "local_target": 0, "local_attempted": 0,
                    "local_candidates_generated": 0, "local_candidates_consumed": 0,
                    "refunded_to_ordinary_attempted": 0,
                    "refunded_to_ordinary_candidates_consumed": 0,
                    "local_seeds_available": 0, "done": False,
                }
                if remaining_stage <= 0 or state_runtime["done"] or row["exact_tried"] >= exact_limit:
                    stage_log["done"] = bool(state_runtime["done"])
                    row["stage_budget_log"].append(stage_log)
                    if state_runtime["done"] or row["exact_tried"] >= exact_limit:
                        break
                    continue
                local_possible = (route[i] == 1)
                local_target = min(local_increment, remaining_stage) if local_possible else 0
                ordinary_target = min(ordinary_increment, max(0, remaining_stage - local_target))
                stage_log["ordinary_target"] = ordinary_target
                stage_log["local_target"] = local_target
                if ordinary_target > 0 and processed < len(trials):
                    consumed, attempted = _run_budgeted_slice(
                        trials[processed:], local=False, max_new_attempts=ordinary_target,
                        abs_limit=stage_abs_limit)
                    processed += consumed
                    row["ordinary_candidates_consumed"] += consumed
                    stage_log["ordinary_candidates_consumed"] += consumed
                    stage_log["ordinary_attempted"] += attempted
                local_attempted = 0
                local_generated = 0
                local_consumed = 0
                local_seed_count = 0
                if (not state_runtime["done"] and not state_runtime["budget_exhausted"]
                        and local_target > 0 and route[i] == 1
                        and row["exact_tried"] < min(stage_abs_limit, exact_limit)):
                    seeds = _v3_select_seeds(stage_index)
                    local_seed_count = len(seeds)
                    local_quota = min(local_target, min(stage_abs_limit, exact_limit) - row["exact_tried"])
                    local_cache = state_runtime["v3_local_cache"]
                    def seed_key(reason, item):
                        target = item[2].get("target_mm") or [0.0, 0.0, 0.0]
                        return (reason, tuple(round(float(x), 2) for x in target[:3]),
                                round(float(item[2].get("swivel_deg", 0.0)), 2))
                    for reason_key, item, category in seeds:
                        if (local_quota <= 0 or state_runtime["done"]
                                or state_runtime["budget_exhausted"]
                                or row["exact_tried"] >= min(stage_abs_limit, exact_limit)):
                            break
                        key = seed_key(reason_key, item)
                        cache = local_cache.get(key)
                        if cache is None:
                            cache = {"trials": [], "cursor": 0, "limit": 0}
                            local_cache[key] = cache
                        while (local_quota > 0 and not state_runtime["done"]
                               and not state_runtime["budget_exhausted"]
                               and row["exact_tried"] < min(stage_abs_limit, exact_limit)):
                            if cache["cursor"] >= len(cache["trials"]):
                                old_len = len(cache["trials"])
                                new_limit = min(120, max(8, old_len * 2,
                                                         min(stage_abs_limit, exact_limit) - row["exact_tried"] + 2))
                                if new_limit <= old_len:
                                    break
                                detail_seed = dict(item[2])
                                detail_seed["failure_reason"] = reason_key
                                detail_seed["failure_category"] = category
                                new_trials = _local_refinement_trials(
                                    model, geometry, state_runtime["q"], translation, reference_pose, initial_joints,
                                    route, i, large, detail_seed, item[1], new_limit,
                                    policy=policy, trial_surface=item[5] if len(item) > 5 else None)
                                cache["trials"] = new_trials
                                cache["limit"] = new_limit
                                added = max(0, len(new_trials) - old_len)
                                row["local_refinement_candidates"] += added
                                local_generated += added
                            if cache["cursor"] >= len(cache["trials"]):
                                break
                            _, trial, detail = cache["trials"][cache["cursor"]]
                            cache["cursor"] += 1
                            local_consumed += 1
                            before_exact = row["exact_tried"]
                            accepted = attempt(trial, detail, local=True)
                            if row["exact_tried"] > before_exact:
                                local_attempted += 1
                                local_quota -= 1
                            if accepted:
                                break
                stage_log["local_seeds_available"] = local_seed_count
                stage_log["local_attempted"] = local_attempted
                stage_log["local_candidates_generated"] = local_generated
                stage_log["local_candidates_consumed"] = local_consumed
                if (not state_runtime["done"] and not state_runtime["budget_exhausted"]
                        and processed < len(trials)
                        and row["exact_tried"] < min(stage_abs_limit, exact_limit)):
                    refund_budget = min(stage_abs_limit, exact_limit) - row["exact_tried"]
                    consumed, attempted = _run_budgeted_slice(
                        trials[processed:], local=False, max_new_attempts=refund_budget,
                        abs_limit=stage_abs_limit)
                    processed += consumed
                    row["ordinary_candidates_consumed"] += consumed
                    stage_log["refunded_to_ordinary_candidates_consumed"] = consumed
                    stage_log["refunded_to_ordinary_attempted"] = attempted
                stage_log["done"] = bool(state_runtime["done"])
                row["stage_budget_log"].append(stage_log)
                if (state_runtime["done"] or state_runtime["budget_exhausted"]
                        or row["exact_tried"] >= exact_limit):
                    break
        elif policy.staged_budget:
            stage_cap = exact_limit
            stage_caps = [cap for cap in (5, 12, 24, 48) if cap <= max(stage_cap, 5)]
            if not stage_caps:
                stage_caps = [5]
            processed = 0
            for cap in stage_caps:
                call_cap = min(cap, len(trials), exact_limit)
                if processed < call_cap:
                    if run_trials(trials[processed:call_cap], max_total=call_cap):
                        processed = call_cap
                        break
                    processed = call_cap
                if state_runtime["done"] or row["exact_tried"] >= exact_limit:
                    break
                if cap >= 12 and state_runtime["best_variation"] is not None:
                    local_from_seeds(cap)
            if (not state_runtime["done"] and processed < len(trials)
                    and row["exact_tried"] < exact_limit):
                run_trials(trials[processed:], max_total=exact_limit)
        else:
            initial_cap = (min(len(trials), 12) if (adaptive and route[i] == 1)
                           else min(len(trials), exact_limit))
            run_trials(trials[:initial_cap], max_total=initial_cap)
            if (not state_runtime["done"] and adaptive and route[i] == 1
                    and state_runtime["best_variation"] is not None
                    and row["exact_tried"] < exact_limit):
                remaining = exact_limit - row["exact_tried"]
                best = state_runtime["best_variation"]
                local_trials = _local_refinement_trials(
                    model, geometry, state_runtime["q"], translation, reference_pose, initial_joints,
                    route, i, large, best[2], best[1], min(max(remaining, 1), 120),
                    policy=policy, trial_surface=best[5] if len(best) > 5 else None)
                row["local_refinement_candidates"] = len(local_trials)
                for _, trial, detail in local_trials:
                    if attempt(trial, detail, local=True):
                        break
            if (not state_runtime["done"] and adaptive and route[i] == 1
                    and initial_cap < len(trials) and row["exact_tried"] < exact_limit):
                run_trials(trials[initial_cap:], max_total=exact_limit)
        q = state_runtime["q"]
        base = state_runtime["base"]
        surface = state_runtime["surface"]
        joints = state_runtime["joints"]
        best_variation = state_runtime["best_variation"]
        first_feasible = state_runtime["first_feasible"]
        first_accepted = state_runtime["first_accepted"]
        if best_variation is not None and "target_mm" not in row:
            row["best_rejected"] = dict(deficit=best_variation[0], hand=best_variation[1],
                                        detail=best_variation[2])
        hand_final = base["hands"][side] if isinstance(base.get("hands"), dict) else {}
        final_contact = bool(hand_final.get(contact_key))
        succeeded = bool(row.get("applied") and final_contact and hand_final.get("all_clear"))
        if not state_runtime["done"] and state_runtime["early_stop_reason"] is None:
            if state_runtime["budget_exhausted"] or (
                    side_budget is not None
                    and side_budget.unique_exact_candidates >= side_budget.max_unique):
                state_runtime["early_stop_reason"] = "budget_exhausted"
            elif best_variation is not None:
                state_runtime["early_stop_reason"] = "candidates_exhausted"
            else:
                state_runtime["early_stop_reason"] = "no_feasible_candidate"
        budget_exhausted = bool(
            state_runtime["budget_exhausted"]
            or (side_budget is not None
                and side_budget.unique_exact_candidates >= side_budget.max_unique))
        row.update({
            "contact_patch_count": int(hand_final.get("thigh_patches", 0) or 0),
            "strict_two_patch_support": bool(hand_final.get("strict_two_patch_support", False)),
            "semantic_contact": bool(hand_final.get("semantic_contact", False)),
            "thigh_gap_mm": hand_final.get("thigh_gap_mm"),
            "thigh_contact": hand_final.get("thigh_contact"),
            "penetration_mm": float(hand_final.get("hand_thigh_penetration_mm", 0.0) or 0.0),
            "self_intersection_count": int(sum(hand_final.get("self_triangle_pairs", {}).values())),
            "first_feasible_rank": first_feasible,
            "first_accepted_rank": first_accepted,
            "budget_exhausted": budget_exhausted,
            "early_stop_reason": state_runtime["early_stop_reason"],
            "exact_checked": int(row["exact_tried"] + swivel_checked),
            "rejection_counts": dict(rejected),
            "rejection_reason": None if succeeded else (
                _dominant_rejection(rejected) if rejected
                else ("no_exact_candidate" if not trials else "status_rejected")),
            "exact_ms": (perf_counter() - exact_begin) * 1000.0,
            "candidate_counters": dict(counters),
            "budget_summary": side_budget.summary() if side_budget is not None else None,
        })
        report.append(row)
    locked = sorted(set(range(55)).difference(*(ARM[i] for i in range(2) if route[i] != 2)))
    assert torch.equal(pose[locked], q[locked])
    result = dict(route=route, bounds=BOUNDS[large], applied=not torch.equal(pose, q),
                  before=before, after=base, moves=report, locked_pose_exact=True,
                  policy=policy.to_dict(),
                  exact_search_budgets={move["side"]: move.get("exact_search_budget")
                                        for move in report})
    if budgets:
        result["exact_budget_summary"] = {side: budgets[side].summary() for side in budgets}
    return q, result
