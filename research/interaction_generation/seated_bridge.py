"""Opt-in seated support followed by lower-body-locked upper intent refinement."""

from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import solver as frozen
from .geometry import _triangle_relation
from .hand_seed import _world_rotations, dress_hands
from .image_directions import register_pinhole_views
from .pose_priors import unit
from .seated_wrist import _arm_seed, _preserve_toe_seam, _torso_frame, free_seated_sides, wrist_receipt
from .sketch import validate_sketch
from .solver_core import LocalModel, PATCH_LINKS, SparseSkin, natural_residual, sample_atlas
from .thigh_contact import THIGH_SURFACES, seed_thigh_hands


ARM_ROWS = (13, 14, 16, 17, 18, 19, 20, 21, *range(25, 55))
UPPER_BODY_ROWS = (6, 9, *ARM_ROWS)
FIXED_ROWS = np.setdiff1d(np.arange(55), UPPER_BODY_ROWS)
UPPER_LINKS = {"torso", "shoulders", "left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm"}


def _seated_support(edges):
    supports = [e for e in edges if e["role"] == "support"]
    if len(supports) != 3:
        return None
    named = {e["body_part"]: e["surface"] for e in supports}
    if (named.get("left_sole") == named.get("right_sole") == "ground"
            and named.get("pelvis") not in {None, "ground"}):
        return supports
    return None


class UpperBodyModel(LocalModel):
    """Reuse sparse skinning and finite correspondences, with a seated objective."""

    def __init__(self, *args, wrist_goals=None, spine=False, guard_pose=None, **kwargs):
        super().__init__(*args, **kwargs)
        allowed = UPPER_BODY_ROWS if spine else ARM_ROWS
        self.rotation_ids = self.rotation_ids[np.isin(self.rotation_ids[:, 0], allowed)]
        self.lower_count = len(self.rotation_ids)
        self.free_rotations = np.zeros(self.lower_count, dtype=bool)
        self.dim = self.lower_count + 3
        self.wrist_goals = wrist_goals or {}
        self.lower_skin = np.flatnonzero(np.isin(self.skin.weights.argmax(axis=1),
                                                (0, 1, 2, 4, 5, 7, 8, 10, 11)))
        if guard_pose is None:
            self.lower_skin = self.lower_skin[:0]
        else:
            reference, _ = self.skin.evaluate(guard_pose[None], self.t[None])
            self.lower_reference = reference[0, self.lower_skin]

    def unpack(self, x):
        # The three legacy trust-region translation columns stay identically zero.
        poses = np.broadcast_to(self.q, (len(x), 55, 3)).copy()
        i, j = self.rotation_ids.T
        poses[:, i, j] += x[:, :self.lower_count]
        return poses, np.broadcast_to(self.t, (len(x), 3)).copy()

    def residual(self, x, state, decoded=None):
        q, t, points, joints = self.decode(x) if decoded is None else decoded
        entries, scene_near, scene_normals, separating = state
        values = []
        for edge, ids, (target, normal, attached) in zip(self.contact, self.layout, entries, strict=True):
            sample = points[:, ids]
            if attached is not None:
                corners, barycentric = attached
                triangles = points[:, corners]
                target = np.einsum("bpvc,pv->bpc", triangles, barycentric)
                normal = unit(np.cross(triangles[:, :, 1] - triangles[:, :, 0],
                                       triangles[:, :, 2] - triangles[:, :, 0]))
            delta = sample - target
            signed = (delta * normal).sum(axis=-1)
            distance = np.linalg.norm(delta, axis=-1)
            if edge["role"] == "clearance":
                distance = signed if edge["surface"] == "ground" else distance
                values.append(np.maximum(.014 - distance, 0.) * 3.)
                continue
            chosen = np.argsort(distance[0])[:max(3, int(np.ceil(len(ids) * .40)))]
            tangent = delta - normal * signed[..., None]
            margin = .0020 if attached is not None else .0045
            strength = 4. if edge["role"] == "support" else 2.5
            values.append((signed[:, chosen] - margin) * strength)
            values.append(tangent[:, chosen].reshape(len(x), -1))
            values.append(np.minimum(signed - (0. if attached is not None else .0005), 0.) * 4.)
        scene_gap = ((points[:, self.collision] - scene_near) * scene_normals).sum(axis=-1)
        values.append(np.minimum(scene_gap - .0015, 0.) * 3.5)
        if len(self.lower_skin):
            movement = points[:, self.lower_skin] - self.lower_reference
            # Whole-template pose correctives can move hip and foot skin even
            # when the pelvis, legs and root are held fixed in pose space.
            values.append(movement.reshape(len(x), -1) * 1.8)
        if separating is not None:
            projected = np.einsum("bnstc,nc->bnst", points[:, self.triangles], separating)
            separation = projected[:, :, 1].min(axis=-1) - projected[:, :, 0].max(axis=-1)
            values.append(np.maximum(.00060 - separation, 0.) * 40.)
        for side, (origin, frame, low, high) in self.wrist_goals.items():
            local = (joints[:, 20 + side] - origin) @ frame.T
            values.append((local - np.clip(local, low, high)) * 2.)
        values.append(natural_residual(q, joints, self.active) * .55)
        directions = {obs["view_id"]: self.pinhole[obs["view_id"]].project(joints)
                      for obs in self.observations} if self.pinhole is not None else {}
        for cue in self.observations:
            a, b = PATCH_LINKS[cue["segment"]]
            if self.pinhole is None:
                projected = unit((joints[:, b] - joints[:, a]) @ self.axes.T)
            else:
                xy, visible = directions[cue["view_id"]]
                projected = self.pinhole[cue["view_id"]].directions(xy, visible, a, b)
            weight = cue.get("confidence", .75) * self.direction_weight
            values.append((projected - cue["direction_xy"]) * (.045 * weight))
        regularize = np.where(np.isin(self.rotation_ids[:, 0], (6, 9)), .35, .022)
        values.append(x[:, :self.lower_count] * regularize)
        values.append(x[:, self.lower_count:] * .1)
        return np.concatenate(values, axis=1)


def _wrist_goals(body, cad, q, t, sides):
    if not sides:
        return {}, {}
    with torch.inference_mode():
        _, joints = body(torch.from_numpy(q), torch.from_numpy(t), mesh=False)
    joints = joints.numpy()
    receipt = wrist_receipt(joints, cad, sides)
    root, frame, _ = _torso_frame(joints)
    desired = {side: (root, frame, np.array(data["torso_target_low_mm"]) / 1000,
                      np.array(data["torso_target_high_mm"]) / 1000)
               for side in sides if (data := receipt.get(("left", "right")[side]))}
    return desired, receipt


def _upper_seed(body, verifier, cad, contacts, observations, axes, foundation, variant, free_sides):
    q, t = foundation.q, foundation.t
    if free_sides:
        with torch.inference_mode():
            _, joints = body(torch.from_numpy(q), torch.from_numpy(t), mesh=False)
        q = _arm_seed(body, q, joints.numpy(), cad, free_sides)
        if q is not None:
            toes = foundation.report["self_intersection"].get("intrinsic_toe_pairs", [])
            q = _preserve_toe_seam(body, q, t, free_sides, toes)
        return q
    settings = {"pose_observations": observations, "view_axes": axes}
    external = [edge for edge in contacts if edge["surface"] not in THIGH_SURFACES]
    q = dress_hands(body, cad, external, settings, q, t, variant=variant)
    if len(external) != len(contacts):
        q = seed_thigh_hands(body, verifier.thigh_atlas, q, t, contacts,
                            observations=settings, variant=variant)
    return q


def _compact_trial(report, label, score, features):
    return {"label": label, "status": report["status"], "checks": report["checks"],
            "cad_pairs": report["cad"]["surface_pair_count"],
            "blocking_self_pairs": report["self_intersection"]["new_pair_count"],
            "contacts": [{k: r[k] for k in ("body_part", "surface", "status", "close_count", "min_distance_mm")}
                         for r in report["contacts"]],
            "reasons": frozen._exact_reason(report) + features.get("failed", []), "cost": score}


def _axial_roll(body, q, side, shoulder_deg, forearm_deg):
    """Change upper-limb axial roll while retaining elbow/wrist and palm frames."""
    shoulder, elbow, wrist = 16 + side, 18 + side, 20 + side
    frames = _world_rotations(body, q)
    rest = body.rest_joints.numpy()
    upper_axis = unit(frames[shoulder] @ (rest[elbow] - rest[shoulder]))
    lower_axis = unit(frames[elbow] @ (rest[wrist] - rest[elbow]))
    shoulder_world = Rotation.from_rotvec(np.deg2rad(shoulder_deg) * upper_axis).as_matrix() @ frames[shoulder]
    elbow_world = Rotation.from_rotvec(np.deg2rad(forearm_deg) * lower_axis).as_matrix() @ frames[elbow]
    parent_world = frames[body.parents[shoulder - 1]]
    result = q.copy()
    result[[shoulder, elbow, wrist]] = Rotation.from_matrix(
        [parent_world.T @ shoulder_world, shoulder_world.T @ elbow_world,
         elbow_world.T @ frames[wrist]]).as_rotvec()
    return result


def _guarded_rolls(body, q, t, pairs):
    """Rank bounded rotations on exact witness triangles before full evaluation."""
    if not pairs:
        return []
    selected = body.faces[np.asarray(pairs[:64])]
    vertex_ids = np.unique(selected)
    slots = np.searchsorted(vertex_ids, selected)
    skin = SparseSkin(body, vertex_ids)
    steps = ((0., -18.), (0., 18.), (-15., 0.), (15., 0.), (0., 0.))
    proposed = np.stack([_axial_roll(body, _axial_roll(body, q, 0, *left), 1, *right)
                         for left in steps for right in steps
                         if left != (0., 0.) or right != (0., 0.)])
    vertices, _ = skin.evaluate(proposed, np.broadcast_to(t, (len(proposed), 3)))
    hits = [sum(_triangle_relation(a, b)[0] for a, b in sample[slots]) for sample in vertices]
    rank = np.argsort(np.asarray(hits), kind="stable")
    return [(proposed[i], hits[i]) for i in rank[:4] if hits[i] < len(slots)]


def _try_upper(body, verifier, cad, atlas, contacts, observations, axes, pinhole, foundation,
               config, extra_accept, ledger):
    q, t = foundation.q, foundation.t
    optional_upper = [e for e in contacts if e["role"] != "support"]
    arm_intent = any(e["body_part"].endswith(("_palm", "_elbow")) for e in optional_upper)
    sides = () if arm_intent else free_seated_sides(contacts, cad.regions)
    goals, before = _wrist_goals(body, cad, q, t, sides)
    logs = []
    pairs = []

    def examine(pose, caption, score, weight):
        pose = np.asarray(pose, dtype=np.float32)
        if not np.array_equal(pose[FIXED_ROWS], q[FIXED_ROWS]):
            raise RuntimeError("Upper intent changed a fixed pelvis or leg rotation.")
        receipt = frozen._exact(verifier, cad, contacts, pose, t, ledger)
        _, wrists = _wrist_goals(body, cad, pose, t, sides)
        missed = bool(sides and (len(wrists) != len(sides)
                                 or not all(r["target_met"] for r in wrists.values())))
        failures = ["free_wrist_target"] if missed else []
        feats = {"stage": "locked_upper", "direction_used": "nonzero" if weight else "zero_fallback",
                 "direction_weight": weight, "fixed_lower_pose_bitwise": True,
                 "seated_free_wrist": {"before": before, "after": wrists,
                                       "already_in_zone": not missed and caption == "same_foundation_full_intent",
                                       "adopted": not missed and receipt["status"] == "pass"
                                       and not np.array_equal(pose, q)}
                 if sides else None, "failed": failures}
        status = receipt["status"] == "pass" and not missed
        if status and extra_accept:
            status, custom = extra_accept(pose, t, receipt)
            feats.update(custom)
        logs.append(_compact_trial(receipt, caption, score, feats))
        if sides:
            logs[-1]["wrist"] = feats["seated_free_wrist"]
        return (frozen.Candidate(pose, t.copy(), receipt, foundation.start, score, feats) if status else None,
                receipt, feats)

    base, base_full, base_features = examine(q, "same_foundation_full_intent", foundation.cost, 0.)
    if base is not None and not (optional_upper and observations):
        return base, None, logs
    for variant in range(3 if optional_upper else 1):
        weight = ((1., .35, 0.)[variant] if observations else 0.)
        used_cues = observations if weight else []
        started = perf_counter()
        seed = _upper_seed(body, verifier, cad, contacts, used_cues if pinhole is None else [],
                           axes, foundation, variant, sides)
        ledger["analytic_ik_s"] += perf_counter() - started
        if seed is None:
            continue
        passed, inspected, _ = examine(seed, f"analytic_upper_{variant}", foundation.cost, 0.)
        if passed and not used_cues:
            return passed, None, logs
        if passed and used_cues:
            # Keep a feasible analytic backup if the direction objective cannot be accepted.
            backup = passed
        else:
            backup = None
        if (variant == 0 and inspected["cad"]["status"] == "pass"
                and inspected["checks"]["contacts"] == "pass"):
            for number, (roll, sparse_hits) in enumerate(_guarded_rolls(
                    body, seed, t, inspected["self_intersection"]["new_pairs"])):
                rescued, trial, _ = examine(roll, f"bounded_axial_roll_{number}", foundation.cost, 0.)
                logs[-1]["retained_witness_pairs"] = sparse_hits
                if rescued:
                    return rescued, None, logs
                if (trial["cad"]["status"] == "pass" and trial["checks"]["contacts"] == "pass"
                        and trial["self_intersection"]["new_pair_count"]
                        < inspected["self_intersection"]["new_pair_count"]):
                    seed, inspected = roll, trial
        pairs = list(dict.fromkeys((*pairs, *map(tuple, inspected["self_intersection"]["new_pairs"]))))[:38]
        witnessed = frozen._cad_witness_vertices(body, inspected)
        expanded = {**atlas, "collision": np.unique(np.r_[atlas["collision"], witnessed])}
        local = UpperBodyModel(
            body, cad, expanded, contacts, used_cues, axes, seed, t, ledger,
            triangle_pairs=pairs, direction_weight=weight, pinhole=pinhole,
            thigh_atlas=verifier.thigh_atlas, wrist_goals=goals,
            spine=bool(variant == 2 and optional_upper), guard_pose=q)
        repaired, frozen_t, score, _, trace = frozen._refine(local, config)
        assert np.array_equal(frozen_t, t)
        passed, inspected, _ = examine(repaired, f"refined_upper_{variant}", score, weight)
        logs[-1]["trace"] = trace
        if passed or backup:
            return passed or backup, None, logs
    if base is not None:
        return base, None, logs
    partial_features = {**base_features, "direction_used": "zero_fallback", "partial_intent": True,
                        "verified_support": foundation.report["checks"]["support"] == "pass"}
    partial = frozen.Candidate(q, t, base_full, foundation.start, foundation.cost, partial_features)
    return None, partial, logs


def solve(body, verifier, cad, sketch, semantic_regions, view_axes, *, config=frozen.SolverConfig(),
          starting_pose=None, known_contacts=None, certified_initial=None, extra_accept=None,
          view_camera=None, view_cameras=None):
    """Run the opt-in staged seat solver, forwarding all other interactions unchanged."""
    def delegate():
        return frozen.solve(body, verifier, cad, sketch, semantic_regions, view_axes, config=config,
                            starting_pose=starting_pose, known_contacts=known_contacts,
                            certified_initial=certified_initial, extra_accept=extra_accept,
                            view_camera=view_camera, view_cameras=view_cameras)

    if sketch is None or starting_pose is not None:
        return delegate()
    sketch = validate_sketch(sketch)
    if sketch["record_kind"] != "image_observation" or not any(
            "pelvis" in row["body_parts"] for h in sketch["hypotheses"] for row in h["contacts"]):
        return delegate()
    from .seated_foundation import find_foundations
    from .seated_wrist_bridge import rebind_armrests

    started = perf_counter()
    atlas = sample_atlas(body)
    cad = rebind_armrests(cad, semantic_regions)
    groups = []
    exclusions = []
    for hypothesis in sketch["hypotheses"]:
        options, rejected = frozen.resolve_observation(hypothesis["contacts"], semantic_regions, set(cad.regions),
                                                       allow_thigh_touch=config.allow_thigh_touch)
        exclusions.extend({"hypothesis": hypothesis["id"], "reason": reason} for reason in rejected)
        for assignment, edges in enumerate(options):
            contacts = [dict(body_part=p, surface=s, role=r, samples=atlas[p].tolist()) for p, s, r in edges]
            supports = _seated_support(contacts)
            if supports:
                groups.append((f"{hypothesis['id']}:{assignment}", supports, contacts, hypothesis))
    if not groups:
        return delegate()
    axes = np.asarray(view_axes)
    pinhole = (register_pinhole_views([v["view_id"] for v in sketch["views"]], axes,
                                    view_camera=view_camera, view_cameras=view_cameras)
               if config.retreat_image_directions else None)
    ledger = frozen._ledger()
    logs, upper_logs, solutions = [], [], []
    partial, diagnostic = None, None
    starts = 0
    for name, supports, contacts, hypothesis in groups:
        remaining = config.max_starts - starts
        if not remaining:
            break
        base = find_foundations(body, verifier, cad, supports,
                                max_starts=remaining, max_iterations=config.max_iterations)
        logs.extend(base["logs"])
        starts += base["starts_used"]
        if base["diagnostic"] is not None:
            diagnostic = base["diagnostic"]
        for label, value in base["timing"].items():
            if label in ledger and label != "elapsed_s":
                ledger[label] += value
        observations = [cue for cue in hypothesis.get("pose_observations", ())
                        if cue["segment"] in UPPER_LINKS and cue["visibility"] != "ambiguous"]
        for found in base["solutions"]:
            accepted, fallback, trace = _try_upper(body, verifier, cad, atlas, contacts, observations, axes,
                                                   pinhole, found, config, extra_accept, ledger)
            upper_logs.append({"hypothesis": name, "foundation_start": found.start, "trials": trace})
            if accepted is not None:
                solutions.append(accepted)
                if len(solutions) >= config.max_solutions:
                    break
            elif partial is None:
                partial = fallback
        if len(solutions) >= config.max_solutions:
            break
    ledger["elapsed_s"] = perf_counter() - started
    status = ("pass" if solutions else "partial_intent" if partial is not None else
              "budget_exhausted" if starts else "condition_excluded")
    return {"status": status, "solutions": solutions, "diagnostic": partial or diagnostic, "logs": logs,
            "upper_logs": upper_logs, "starts_used": starts, "timing": ledger, "excluded": exclusions,
            "direction_used": solutions[0].features["direction_used"] if solutions else None,
            "direction_observations_available": bool(any(h.get("pose_observations") for h in sketch["hypotheses"])),
            "layered": True}
