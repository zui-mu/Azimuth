"""Construct independently authored, same-body pose recipes in the development table frame.

The external frozen research checkout is used only by this asset-authoring process.
Its verifier and authored contact graphs never enter the runtime model package.
"""

import argparse
import itertools
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from azimuth.body import load_pose, save_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..geometry.coarse import direct_bone


RECIPES = {
    "staggered_brace": [
        (.10, .31, .36, .11, .064, 18., 0.),
        (-.08, .32, .30, -.07, .07, 22., 0.),
        (.08, .35, .33, .12, .05, 17., 0.),
        (0., .37, .36, -.10, .09, 28., 0.),
        (-.06, .28, .35, .15, .065, 13., 0.),
    ],
    "side_hover": [
        (-.24, .37, .33, .08, .04, 7., -18.),
        (-.20, .32, .32, -.06, .05, 12., -20.),
        (-.19, .34, .39, .06, .04, 10., -12.),
        (-.22, .27, .31, .04, .05, 8., -14.),
    ],
    "edge_half_squat": [
        (.48, .34, .38, .06, .19, 18., 12.),
        (.46, .37, .43, -.07, .16, 16., 5.),
        (.41, .39, .39, .01, .13, 15., -8.),
        (.45, .40, .40, .04, .11, 14., 4.),
    ],
    "corner_peek": [
        (.42, .43, .36, -.12, .063, 12., 16.),
        (.38, .35, .38, .14, .06, 14., 14.),
        (.34, .40, .34, -.07, .07, 10., 18.),
    ],
}


def build(args):
    from interaction_generation.acceptance import StaticVerifier
    from interaction_generation.anchor_perception_data import aimed_arm, edge
    from interaction_generation.boundary_funnel import decode
    from interaction_generation.hand_seed import dress_hands
    from interaction_generation.p5c_batch_yield import OPTIONS, load_body, load_cad, load_inputs
    from interaction_generation.seeds import _pose

    base, cads, _ = load_inputs(args.template)
    cad, identity = load_cad(next(row for row in cads if row["id"] == "table_variant"))
    if identity["file_sha256"] != sha256(args.cad) or sha256(base) != sha256(args.template):
        raise ValueError("Authoring requires the locked development CAD and neutral template")
    body, atlas = load_body(base, "neutral")
    verifier = StaticVerifier(body, **OPTIONS)
    from interaction_generation import acceptance

    fingerprint = sha256(Path(acceptance.__file__))
    axes = body.model_to_chair.numpy().astype(float)
    rest = body.rest_joints.numpy() @ axes.T
    rest_vertices = body.template.numpy() @ axes.T
    top = cad.triangles[list(cad.regions["table_top"])]
    lower, upper = top.min(axis=(0, 1)), top.max(axis=(0, 1))
    sole = [edge(atlas, f"{side}_sole", "ground") for side in ("left", "right")]
    palms = [edge(atlas, f"{side}_palm", "table_top") for side in ("left", "right")]
    foot_z = [rest[j, 2] - rest_vertices[atlas[e["body_part"]], 2].min() + .0015
              for j, e in zip((7, 8), sole, strict=True)]
    skin_labels = body.weights.numpy().argmax(axis=1)
    foot_masks = [np.isin(skin_labels, ids) for ids in ((7, 10), (8, 11))]

    def candidates(kind):
        if args.direct_squat and kind == "edge_half_squat":
            # Author a new bent-knee standing base with symmetric ankle
            # compensation, then place that intact stance beside the table.
            for depth, knees, arm, lean in itertools.product(
                    (.38, .48), (36., 32., 42.), (-35., -28.), (10., 6.)):
                q = np.zeros((55, 3), dtype=np.float32)
                q[[1, 2], 2] = np.deg2rad([5., -5.])
                q[[7, 8], 2] = -q[[1, 2], 2]
                q[[16, 17], 2] = np.deg2rad([arm, -arm])
                q[[1, 2], 0] -= np.deg2rad(knees*.55)
                q[[4, 5], 0] = np.deg2rad(knees)
                q[[7, 8], 0] -= np.deg2rad(knees*.45)
                q[[3, 6, 9], 0] = np.deg2rad(-lean/3.)
                q[0] = axes[2] * np.deg2rad(12.)
                vertices, _ = decode(body, q, np.zeros(3, dtype=np.float32))
                t = (np.array([.48, lower[1]-depth, .0015-vertices[:, 2].min()]) @ axes).astype(np.float32)
                yield q, t, sole, dict(stance="direct_bent_knee", knee_deg=knees, arm_deg=arm,
                                       lean_deg=lean, front_gap_m=depth)
            return
        for recipe in RECIPES[kind]:
            x, distance, stance, stagger, drop, tilt, yaw = recipe
            y = lower[1] - distance
            feet = np.array([[x-stance/2, y-stagger/2, foot_z[0]],
                             [x+stance/2, y+stagger/2, foot_z[1]]])
            root = np.array([x, y, rest[0, 2]-rest_vertices[:, 2].min()-drop])
            for _ in range(3):
                q, t = _pose(rest, body.parents, root, feet, {}, tilt, False,
                             [0., .035, 0., 0.], [], axes)
                q[0] = (Rotation.from_rotvec(axes[2] * np.deg2rad(yaw))
                        * Rotation.from_rotvec(q[0])).as_rotvec()
                vertices, _ = decode(body, q, t)
                feet[:, 2] += [.0015 - vertices[mask, 2].min() for mask in foot_masks]
            if kind == "staggered_brace":
                for hand_depth, width, side_bias in itertools.product((.09, .13), (.23, .28), (0., .055)):
                    goals = [dict(e, target_xyz_m=[x + sign*width, lower[1]+hand_depth+sign*side_bias, upper[2]])
                             for sign, e in zip((-1, 1), palms, strict=True)]
                    pose = dress_hands(body, cad, goals, (), q.copy(), t)
                    yield pose, t, sole + palms, dict(stance=recipe, landing=[hand_depth, width, side_bias])
            elif args.clear_arms:
                # The first authoring pass can put the free upper arm against
                # the rib cage. Aim it in the furniture frame, preserving the
                # independently authored root, trunk and foot placement.
                for flare in (.60, .84):
                    pose = q.copy()
                    for side, sign in enumerate((-1, 1)):
                        _, j = decode(body, pose, t)
                        direct_bone(body, pose, 16+side, j[16+side], j[18+side], [sign*flare, .08, -.85])
                        _, j = decode(body, pose, t)
                        direct_bone(body, pose, 18+side, j[18+side], j[20+side], [sign*.45, .32, -.75])
                    if kind == "side_hover":
                        _, j = decode(body, pose, t)
                        for lift, roller in itertools.product((.12, .16, .19), (40, -40, 65, -65, 0)):
                            target = np.array([min(upper[0]-.06, j[20, 0]+.16), lower[1]-.025, upper[2]+lift])
                            adjusted = aimed_arm(body, pose, j, 0, target-j[20], roller)
                            if adjusted is not None:
                                yield adjusted, t, sole, dict(stance=recipe, flare=flare,
                                                             wrist_target_m=target.tolist(), roll_deg=roller)
                    else:
                        yield pose, t, sole, dict(stance=recipe, flare=flare)
            elif kind == "side_hover":
                _, j = decode(body, q, t)
                for lift, roller in itertools.product((.075, .105, .135), (0, 23, -23)):
                    target = np.array([j[20, 0] + .07, lower[1]+.046, upper[2]+lift])
                    pose = aimed_arm(body, q, j, 0, target-j[20], roller)
                    if pose is not None:
                        yield pose, t, sole, dict(stance=recipe, wrist_target_m=target.tolist(), roll_deg=roller)
            else:
                yield q, t, sole, dict(stance=recipe)

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    began = perf_counter()
    attempts = []
    sources = list(read_json(args.prior)["sources"]) if args.prior else []
    historical = [
        ("p5d_single", "p5d-table-standing", "train_seen", args.p5d, sole + [palms[0]], ("right_palm",)),
        ("p6c_bilateral", "p6c-programmed-rgb-neutral", "regression_seen", args.p6c, sole + palms, ()),
    ]

    def trial(ident, name, split, q, t, graph, recipe, void=(), origin=None):
        report = verifier.evaluate(q, t, cad, graph)
        vertices, _ = decode(body, q, t)
        clearance = {part: float(cad.nearest(vertices[atlas[part]]).distance_m.min())
                     for part in void}
        natural = dict(report["checks"])
        natural["free_hand_clearance"] = all(gap >= .015 for gap in clearance.values())
        passed = report["status"] == "pass" and natural["free_hand_clearance"]
        summary = dict(pose_id=ident, recipe=recipe, checks=natural, clearance_m=clearance,
                       intersection=dict(cad=report["cad"]["surface_pair_count"],
                                         self=report["self_intersection"]["new_pair_count"],
                                         labels=report["self_intersection"]["new_label_pairs"][:20]),
                       foot_gaps_mm=[r["min_distance_mm"] for r in report["contacts"][:2]],
                       status="pass" if passed else "fail")
        attempts.append(summary)
        print(ident, len(attempts), summary["status"], natural, summary["intersection"], flush=True)
        if not passed:
            return False
        target = out / f"{ident}.npz"
        save_pose(target, q, t)
        receipt = out / f"{ident}.json"
        write_json(receipt, dict(summary, pose_sha256=sha256(target), verifier_sha256=fingerprint,
                                 cad_sha256=sha256(args.cad), template_sha256=sha256(args.template),
                                 certificate=report, declared_graph=graph, authorized_use="local_development",
                                 source_npz_sha256=sha256(origin) if origin is not None else None))
        sources.append(dict(pose_id=ident, source_family=name, split=split, parent_pose_id=None,
                            source=str(origin) if origin is not None else "independently authored CAD targets",
                            pose=str(target), certificate=str(receipt), authorized_use="local_development"))
        return True

    for ident, lineage, split, p, graph, void in historical:
        if any(row["pose_id"] == ident for row in sources):
            continue
        q, t = load_pose(p)
        trial(ident, lineage, split, q, t, graph, dict(historical_original=str(p)), void, p)

    for kind in RECIPES:
        if sum(s["split"] == "train_seen" for s in sources) >= 4 or perf_counter()-began > args.seconds:
            break
        if any(row["pose_id"] == kind for row in sources):
            continue
        void = () if kind == "staggered_brace" else ("left_palm", "right_palm")
        for q, t, graph, recipe in candidates(kind):
            if perf_counter()-began > args.seconds:
                break
            if any(trial(kind, f"l4-authored-{kind}", "train_seen", item, t, graph,
                         dict(recipe, jaw_deg=jaw), void)
                   for jaw in ((1.5, 2.9) if args.clear_arms else (.5, 1.5, 2.9, 0.))
                   for item in [jaw_pose(q, jaw)]):
                break

    write_json(out / "author_attempts.json", attempts)
    write_json(out / "sources.json", dict(sources=sources, author_seconds=perf_counter()-began,
                                         recipe_order=list(RECIPES), budget_seconds=args.seconds))


def jaw_pose(q, degrees):
    result = q.copy()
    result[22, 0] = np.deg2rad(degrees)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cad", "template", "p5d", "p6c", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--seconds", type=float, default=4500.)
    parser.add_argument("--prior", type=lambda value: Path(value).resolve())
    parser.add_argument("--clear-arms", action="store_true")
    parser.add_argument("--direct-squat", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    build(args)


if __name__ == "__main__":
    main()
