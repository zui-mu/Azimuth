"""Generate poses and metre-scale furniture in three disjoint splits."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
import build_cases as source
import furniture
from azimuth.body import load_pose, save_pose

SPECS = {
    "train": ((.390, .98, .432), (.414, 1.19, .446), (.448, 1.05, .460), (.475, 1.26, .490)),
    "val": ((.402, 1.07, .440), (.463, 1.21, .478)),
    "blind": ((.399, 1.24, .455), (.466, 1.085, .481)),
}
FAMILIES = {"train": 3, "val": 2, "blind": 3}
SEED = {"train": 81324, "val": 81346, "blind": 81382}
ACTIONS = ("base", "reach", "left", "right", "combined")


@torch.no_grad()
def build(split):
    furniture.HERE = HERE
    body = source.source.arms.make_builder(source.PROJECT).model
    neutral, location = load_pose(source.PROJECT / "model/seated_pose.npz")
    rows = []
    for ordinal, dims in enumerate(SPECS[split], 1):
        name = f"bench_support_{split}_{ordinal:02d}"
        furniture.SIZES[name] = (split, "bench", *dims)
        furniture.save_asset(name)
        asset = furniture.geometry(HERE / "furniture" / name)
        pilot = source.PilotBuilder(body, neutral, location, asset)
        mesh = source.MeshTraining(body, asset)
        for number in range(FAMILIES[split]):
            family = f"{name}_{number + 1:02d}"
            for attempt in range(4):
                seed = [SEED[split], ordinal, number] + ([attempt] if attempt else [])
                rng = np.random.default_rng(np.random.SeedSequence(seed))
                try:
                    cases, combined_side = source.family(pilot, mesh, rng, number + ordinal)
                    break
                except RuntimeError as error:
                    if attempt == 3 or str(error) != f"Could not make a supported family on {name}":
                        raise
                    print("retry geometry-screened proposals", family, attempt + 1, flush=True)
            for action in ACTIONS:
                (vertices, joints, pose, translation), check, heights = cases[action]
                case = f"{family}_{action}"
                path = HERE / "references/cases" / case / "reference"
                path.mkdir(parents=True, exist_ok=True)
                save_pose(path / "pose.npz", pose, translation)
                np.savez_compressed(path / "mesh.npz", vertices=vertices, joints_m=joints, faces=body.faces)
                lifted = combined_side if action == "combined" else action if action in source.SIDES else None
                row = dict(id=case, family=family, furniture=name, split=split, action=action,
                           lifted_side=lifted, height_mm=heights, seat_height_mm=dims[0]*1000)
                furniture.write(path / "quality.json", dict(**row, geometry=check))
                row["reference_sha256"] = {key: sha256((path / key).read_bytes()).hexdigest()
                                            for key in ("pose.npz", "mesh.npz", "quality.json")}
                rows.append(row)
            print("built", family, flush=True)
    furniture.write(HERE / "references" / f"{split}.json", dict(examples=rows))


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for split in sys.argv[1:] or SPECS:
        build(split)
