"""Build matched furniture layouts and validated SMPL-X reference poses."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
import build_cases as builder
import furniture
from azimuth.body import load_pose, save_pose
from azimuth.collision import assess_mesh

ACTIONS = ("base", "reach", "left", "right")
SOLVER = builder.source
SPLITS = {"train": (12, 3, 507271), "val": (4, 1, 507341), "blind": (4, 2, 507491)}
PILOT = {"train": (2, 1, 507173), "val": (2, 1, 507199)}


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def layouts(split, index, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    kind = ("bench", "bench", "bed", "bed")[index % 4]
    height = float(rng.uniform(.392, .455))
    width = float(rng.uniform(1.02, 1.29))
    depth = float(rng.uniform(.423, .480) if kind == "bench" else rng.uniform(1.58, 1.79))
    return split, kind, height, width, depth


def add_box(asset, tag, low, high):
    asset["collision_boxes"].append(dict(name=tag, min=low, max=high, material="frame"))


def brace(asset, center, z, near):
    """Add a crossbar and its two supporting rails outside the leg contact region."""
    width = asset["seat_contact"]["x"][1] - (0.11 if asset["kind"] == "bench" else 0.115)
    leg_front = asset["seat_contact"]["y"][1] - (0.07 if asset["kind"] == "bench" else 0.13)
    leg_back = asset["seat_contact"]["y"][0] + (0.065 if asset["kind"] == "bench" else 0.16)
    anchor = leg_front if near else leg_back
    add_box(asset, "geometry_crossbar", [-width, center - .016, z - .015],
            [width, center + .016, z + .015])
    for sign, side in ((-1, "left"), (1, "right")):
        x = sign * width
        add_box(asset, f"geometry_{side}_rail", [x - .015, min(anchor, center) - .016, z - .015],
                [x + .015, max(anchor, center) + .016, z + .015])
    return asset


def measured(body, asset, fitted):
    vertices, joints, q, t = fitted
    g = assess_mesh(vertices, body.faces, asset, body.template)
    feet = {side: min(gaps.values()) for side, gaps in g["feet_gap_mm"].items()}
    return fitted, g, feet


def valid(g, feet, lifted):
    seat = [x for x in g["seat_gap_mm"].values() if x is not None]
    return bool(seat and -.1 <= min(seat) <= 5. and g["ground_penetration_mm"] <= .1
        and g["maximum_sampled_penetration_mm"] <= .1 and not any(g["intersecting_triangles_by_component"].values())
        and not g["components_enclosed_by_human_mesh"]
        and all(9.5 <= feet[s] <= 66. if s == lifted else -.1 <= feet[s] <= 5.
                for s in builder.SIDES))


def save_asset(root, asset):
    folder = root / "furniture" / asset["id"]
    furniture.write(folder / "furniture.json", asset)
    vertices, faces = furniture.parts_mesh(asset["collision_boxes"])
    lines = [f'o {asset["id"]}']
    lines.extend("v " + " ".join(f"{n:.12f}" for n in v) for v in vertices)
    lines.extend("f " + " ".join(str(n + 1) for n in f) for f in faces)
    (folder / asset["mesh"]).write_text("\n".join(lines) + "\n", encoding="ascii")
    assert furniture.geometry(folder) == asset


def create_families(body, pose, translation, first, second, pair_type, qty, index, seed, fixed_near=False):
    original = builder.PilotBuilder(body, pose, translation, first)
    mesh = builder.MeshTraining(body, first)
    choices = []
    for n in range(qty):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, n, 317]))
        pair = builder.family(original, mesh, rng, n + index)[0]
        choices.append({tag: pair[tag] for tag in ACTIONS})
    if pair_type == "far":
        for group in choices:
            for tag in ACTIONS:
                g, feet = measured(body, second, group[tag][0])[1:]
                if not valid(g, feet, tag if tag in builder.SIDES else None):
                    raise RuntimeError("The far geometry affected a reference pose")
        return choices, [{tag: measured(body, second, group[tag][0]) for tag in ACTIONS} for group in choices]

    target_centers = [.324, .339, .307, .353, .286, .370, .260, .383, .404, .425, .442]
    z = second["floor_z"] + .159
    original_boxes = deepcopy(second["collision_boxes"])
    b_builder = builder.PilotBuilder(body, pose, translation, second)
    all_centers = [None] if fixed_near else target_centers[index % 3:] + target_centers[:index % 3]
    for center in all_centers:
        second["collision_boxes"] = deepcopy(original_boxes)
        if center is not None:
            brace(second, center, z, True)
        counterfactual = [measured(body, second, group["base"][0])[1]
                          for group in choices]
        if not any(r["intersecting_triangles_by_component"]["geometry_crossbar"] for r in counterfactual):
            continue
        candidates = []
        for group in choices:
            alt = {}
            for tag, (fitted, _, original_feet) in group.items():
                lifted = tag if tag in builder.SIDES else None
                measured_original = measured(body, second, fitted)
                if valid(measured_original[1], measured_original[2], lifted):
                    alt[tag] = measured_original
                    continue
                for offset in (35., 55., 75., -35., 95., -55., 115., -75., 135.):
                    state = fitted
                    for side in builder.SIDES:
                        previous_gaps = group[tag][1]["feet_gap_mm"][side]
                        height = max(.6, original_feet[side])
                        slope = previous_gaps["forefoot"] - previous_gaps["heel"]
                        state, _ = SOLVER.lift_leg(b_builder, state, side, height, offset, slope)
                    result = builder.acceptable(b_builder, *state[2:], lifted)
                    if result is not None:
                        alt[tag] = result
                        break
                if tag not in alt:
                    break
            if len(alt) != len(ACTIONS):
                break
            candidates.append(alt)
        if len(candidates) == len(choices):
            return choices, candidates
    raise RuntimeError(f'Could not make a feasible near pair for {second["id"]}')


def build(root, split, pilot):
    pairs, family_count, seed = (PILOT if pilot else SPLITS)[split]
    where = "pilot_" if pilot else ""
    project = furniture.PROJECT
    body = SOLVER.arms.make_builder(project).model
    pose, translation = load_pose(project / "model/seated_pose.npz")
    rows = []
    pairs_report = []
    for p in range(pairs):
        pair_key = f"local_{where}{split}_{p+1:02d}"
        dimensions = layouts(split, p + (0 if pilot else 1), seed)
        assets = []
        near = p % 2 == 0
        pair_type = "near" if near else "far"
        for variant in ("a", "b"):
            name = f"{dimensions[1]}_{pair_key}_{variant}"
            furniture.SIZES[name] = dimensions
            asset = dict(furniture.definition(name), pair_type=pair_type, pair_id=pair_key, variant=variant)
            assets.append(asset)
        a, b = assets
        if near:
            brace(a, .181, a["floor_z"] + .159, True)
        else:
            for asset, offset in zip(assets, (.055, .120), strict=True):
                brace(asset, asset["seat_contact"]["y"][0] + offset, asset["floor_z"] + .090, False)
        assert np.array_equal(furniture.features(a), furniture.features(b))
        assert str(a["collision_boxes"]) != str(b["collision_boxes"])
        boxes_before = deepcopy(b["collision_boxes"])
        for trial in range(8):
            b["collision_boxes"] = deepcopy(boxes_before)
            try:
                af, bf = create_families(body, pose, translation, a, b, pair_type, family_count, p, seed + trial * 131)
                break
            except RuntimeError as exc:
                if trial == 7 or not str(exc).startswith(("Could not make a supported family", "Could not make a feasible near pair")):
                    raise
                print(pair_key, "retry", trial + 1, str(exc), flush=True)
        collisions = sum(measured(body, b, group[tag][0])[1]["intersecting_triangles_by_component"]["geometry_crossbar"] > 0
                         for group in af for tag in ACTIONS)
        assert (collisions > 0) == near
        pairs_report.append(dict(id=pair_key, pair_type=pair_type, crossbar_conflicts=collisions))
        for asset, families in zip(assets, (af,bf), strict=True):
            save_asset(root, asset)
            for m, group in enumerate(families):
                paired_family = f"{pair_key}_family_{m+1:02d}"
                family = f'{paired_family}_{asset["variant"]}'
                for tag, ((v, j, q, t), geom, feet) in group.items():
                    lifted = tag if tag in builder.SIDES else None
                    assert valid(geom, feet, lifted)
                    case = f"{family}_{tag}"
                    folder = root / "references/cases" / case / "reference"
                    folder.mkdir(parents=True, exist_ok=True)
                    save_pose(folder / "pose.npz", q, t)
                    np.savez_compressed(folder / "mesh.npz", vertices=v, joints_m=j, faces=body.faces)
                    row = dict(id=case, family=family, paired_family=paired_family, pair=f"{split}_{p*family_count+m+1:03d}_{tag}",
                               matched_id=f"{paired_family}_{tag}", pair_type=pair_type, variant=asset["variant"],
                               furniture=asset["id"], split=split, kind=asset["kind"], action=tag, lifted_side=lifted,
                               seat_height_mm=round(-asset["floor_z"] * 1000),
                               height_mm=feet, shift="combined" if split=="blind" else None)
                    # Counterfactual mesh failure for variant A under geometry B, independent of RGB.
                    if asset is a:
                        cf = measured(body, b, (v,j,q,t))[1]
                        row["paired_geometry_crossbar_collision"] = bool(cf["intersecting_triangles_by_component"]["geometry_crossbar"])
                    furniture.write(folder / "quality.json", dict(**row, geometry=geom))
                    row["reference_sha256"] = {f: digest(folder/f) for f in ("pose.npz", "mesh.npz", "quality.json")}
                    rows.append(row)
        print(pair_key, pair_type, family_count, "counterfactual crossbar collisions", collisions, flush=True)
    assert len(rows) == pairs * 2 * family_count * len(ACTIONS)
    furniture.write(root / "references" / f"{split}.json", dict(examples=rows, matched_pairs=pairs_report))


def args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("splits", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    options = args()
    root = HERE / "pilot" if options.pilot else HERE
    for split in options.splits or (PILOT if options.pilot else SPLITS):
        build(root, split, options.pilot)
