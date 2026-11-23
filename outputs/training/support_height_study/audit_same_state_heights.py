"""Audit already rendered higher/lower poses with the same support state."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from prepare_estimated import HERE, engine
from azimuth.body import load_pose
from azimuth.collision import _body_regions
from direct_model import digest, read, write

ARCHIVE = HERE.with_name("paired_foot_study")
SIDES = ("left", "right")


def certified(row, regions):
    folder = ARCHIVE / "references" / "cases" / row["id"] / "reference"
    for file, expected in row["reference_sha256"].items():
        assert digest(folder / file) == expected
    check = read(folder / "quality.json")["geometry"]
    assert check["ground_penetration_mm"] <= .1 and check["maximum_sampled_penetration_mm"] <= .1
    assert not any(check["intersecting_triangles_by_component"].values())
    assert not check["components_enclosed_by_human_mesh"]
    z = min(v for v in check["seat_gap_mm"].values() if v is not None)
    feet = {side: min(v.values()) for side, v in check["feet_gap_mm"].items()}
    assert -.1 <= z <= 5. and feet[row["lifted_side"]] > 5.
    other = SIDES[1 - SIDES.index(row["lifted_side"])]
    assert -.1 <= feet[other] <= 5.
    with np.load(folder / "mesh.npz", allow_pickle=False) as saved:
        mesh = saved["vertices"]
    pads = {}
    for side in SIDES:
        parts = [mesh[regions[side][name]] for name in ("heel", "forefoot")]
        pads[side] = np.stack([points[np.argsort(points[:, 2])[:6]].mean(0) for points in parts])
    pose, translation = load_pose(folder / "pose.npz")
    return dict(row=row, q=pose, t=translation, seat_mm=z, feet=feet, pads=pads)


def qualify(a, b):
    row, other_row = a["row"], b["row"]
    side = row["lifted_side"]
    side_index = SIDES.index(side)
    other = SIDES[1 - side_index]
    assert all(row[k] == other_row[k] for k in ("family", "furniture", "split", "lifted_side"))
    assert row["band"] != other_row["band"]
    changed = (1 + side_index, 4 + side_index, 7 + side_index, 10 + side_index)
    fixed = [i for i in range(55) if i not in changed]
    if not np.array_equal(a["q"][fixed], b["q"][fixed]) or not np.array_equal(a["t"], b["t"]):
        return None
    height_gap = b["feet"][side] - a["feet"][side]
    pad_shift = (b["pads"][side] - a["pads"][side]) * 1000.
    excursion = min(height_gap, float(pad_shift[:, 2].mean()))
    fixed_drift = float(np.linalg.norm(b["pads"][other] - a["pads"][other], axis=1).max() * 1000.)
    seat_drift = abs(a["seat_mm"] - b["seat_mm"])
    if excursion < 9. or fixed_drift > 4. or seat_drift > 2.:
        return None
    xy_drift = float(np.linalg.norm(pad_shift[:, :2], axis=1).max())
    return dict(ids=[row["id"], other_row["id"]], bands=[row["band"], other_row["band"]],
                family=row["family"], furniture=row["furniture"], lifted_side=side,
                excursion_mm=excursion, opposite_pad_drift_mm=fixed_drift, seat_drift_mm=seat_drift,
                lifted_pad_xy_drift_mm=xy_drift, near_vertical=xy_drift <= 5.)


def audit(split, regions):
    path = ARCHIVE / "references" / f"{split}.json"
    capture_path = ARCHIVE / "captures" / f"{split}.json"
    capture = read(capture_path)
    assert capture["manifest"] == digest(path)
    groups = defaultdict(list)
    for row in read(path)["examples"]:
        side = row["lifted_side"]
        if side is None:
            continue
        assert all((name := f"captures/plain/cases/{row['id']}/views/{rig['image']}") in capture["images"]
                   and (ARCHIVE / name).is_file() for rig in capture["rigs"][row["furniture"]])
        groups[(row["family"], side)].append(certified(row, regions))
    checked = 0
    passed = []
    for (family, side), options in sorted(groups.items()):
        ordered = sorted(options, key=lambda option: option["feet"][side])
        for a, b in combinations(ordered, 2):
            checked += 1
            value = qualify(a, b)
            if value is not None:
                passed.append(value)
    return dict(checked=checked, pairs=len(passed), families=len({row["family"] for row in passed}),
                near_vertical=sum(row["near_vertical"] for row in passed), references_sha256=digest(path),
                capture_manifest_sha256=digest(capture_path), candidates=passed)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    runtime, _, _, _ = engine()
    regions = _body_regions(runtime.body.template)
    out = {split: audit(split, regions) for split in ("train", "val")}
    write(HERE / "same_state_heights.json", dict(conditions=dict(min_excursion_mm=9., max_opposite_pad_drift_mm=4.,
           max_seat_drift_mm=2., near_vertical_xy_mm=5.), splits=out))
    for split, result in out.items():
        print(split, {name: result[name] for name in ("checked", "pairs", "families", "near_vertical")})


if __name__ == "__main__":
    main()
