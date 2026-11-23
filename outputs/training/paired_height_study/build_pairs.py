"""Generate matched heights, retaining identical angles above each pelvis."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
import build_cases as old
import furniture
from azimuth.body import load_pose, save_pose

HEIGHTS = (400, 435, 470)
SPLITS = {"train": (6, 1.13, .448, 938581), "val": (2, 1.21, .463, 938619),
          "blind": (3, 1.055, .481, 938697)}
POSES = ("base", "reach", "left", "right")
HIGHER = [index for index in range(55) if index not in (1,2,4,5,7,8,10,11)]


def retarget(builder, mesh, reference, lifted):
    _, _, pose, translation = reference[0]
    original_heights = reference[2]
    desired = [original_heights[side]/1000. if side==lifted else .001 for side in old.SIDES]
    for offset in (0., .018, -.018):
        initial = translation.copy()
        initial[1] += offset
        solved, position = old.fit_support(mesh, torch.from_numpy(pose), torch.from_numpy(initial),
                                          desired, reference=True, max_updates=52)
        checked = old.acceptable(builder, solved.numpy(), position.numpy(), lifted)
        if checked is not None and (lifted is None or abs(checked[2][lifted]-1000*desired[old.SIDES.index(lifted)]) <= 4.):
            assert np.array_equal(checked[0][2][HIGHER], pose[HIGHER])
            return checked
    return None


def make_family(builders, meshes, seed, number):
    for trial in range(40):
        rng = np.random.default_rng(np.random.SeedSequence([seed, number, trial]))
        try:
            actions, _ = old.family(builders[1], meshes[1], rng, number + trial)
        except RuntimeError as e:
            if not str(e).startswith("Could not make a supported family"):
                raise
            continue
        matched = {}
        for level in (0, 2):
            matched[level] = {tag:retarget(builders[level], meshes[level], actions[tag],
                                           tag if tag in old.SIDES else None) for tag in POSES}
            if any(result is None for result in matched[level].values()):
                break
        else:
            return [matched[0], actions, matched[2]],trial
    raise RuntimeError(f"No admissible height pairing for {seed}/{number}")


@torch.no_grad()
def build(split):
    count, width, depth, seed = SPLITS[split]
    furniture.HERE = HERE
    body = old.source.arms.make_builder(old.PROJECT).model
    pose, translation = load_pose(old.PROJECT / "model/seated_pose.npz")
    names = [f"bench_height_{split}_{height}" for height in HEIGHTS]
    builders, meshes = [], []
    for name, height in zip(names, HEIGHTS, strict=True):
        furniture.SIZES[name] = (split, "bench", height/1000, width, depth)
        furniture.save_asset(name)
        asset = furniture.geometry(HERE / "furniture" / name)
        builders.append(old.PilotBuilder(body, pose, translation, asset))
        meshes.append(old.MeshTraining(body, asset))
    rows = []
    for number in range(count):
        cases, attempt = make_family(builders, meshes, seed, number)
        for height, name, actions in zip(HEIGHTS, names, cases, strict=True):
            family = f"{name}_{number+1:02d}"
            for action in POSES:
                (v,j,q,t),checks,heights = actions[action]
                case = f"{family}_{action}"
                path = HERE / "references/cases" / case / "reference"
                path.mkdir(parents=True, exist_ok=True)
                save_pose(path / "pose.npz", q,t)
                np.savez_compressed(path / "mesh.npz", vertices=v, joints_m=j, faces=body.faces)
                row = dict(id=case, family=family, pair=f"{split}_{number+1:02d}_{action}",
                           furniture=name, split=split, action=action, height_mm=heights,
                           lifted_side=action if action in old.SIDES else None, seat_height_mm=height)
                furniture.write(path / "quality.json", dict(**row, geometry=checks))
                row["reference_sha256"] = {file:sha256((path / file).read_bytes()).hexdigest()
                                            for file in ("pose.npz","mesh.npz","quality.json")}
                rows.append(row)
        print(split, number+1, "proposal", attempt+1, flush=True)
    furniture.write(HERE / "references" / f"{split}.json", dict(examples=rows))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for group in sys.argv[1:] or SPLITS:
        build(group)
