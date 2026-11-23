"""Construct controlled single-shift probes without adding them to training splits."""
from copy import deepcopy
from pathlib import Path
from shutil import copy2

import numpy as np
import torch

from build_contact import (
    ACTIONS, HERE, SOLVER, brace, builder, create_families, digest, furniture, measured, save_asset, valid,
)
from azimuth.body import load_pose, save_pose


def selection(rows, which):
    pairs = list(dict.fromkeys(row["paired_family"].rsplit("_family_", 1)[0]
                              for row in rows if row["pair_type"] == which))
    return pairs


def families(rows, pair_ids):
    return [row for row in rows if any(row["paired_family"] == id + "_family_01" for id in pair_ids)]


def asset(row):
    return furniture.geometry(HERE / "furniture" / row["furniture"])


def ref(root, row):
    return root / "references/cases" / row["id"] / "reference"


def move_reference(root, original, revised, geometry=None):
    dest = ref(root, revised)
    dest.mkdir(parents=True, exist_ok=True)
    source = ref(HERE, original)
    for name in ("pose.npz", "mesh.npz", "quality.json"):
        copy2(source/name, dest/name)
    if geometry is not None:
        furniture.write(dest/"quality.json", dict(**revised, geometry=geometry))
    revised["reference_sha256"] = {name: digest(dest/name) for name in ("pose.npz", "mesh.npz", "quality.json")}


def copy_axis(name, rows, body):
    root = HERE / "axis" / name
    assets = {}
    selected = []
    for row in rows:
        old_id = row["furniture"]
        if old_id not in assets:
            geometry = asset(row)
            if name == "geometry":
                geometry = deepcopy(geometry)
                geometry["id"] += "_new_rear_bar"
                geometry["collision_boxes"] = [part for part in geometry["collision_boxes"]
                                               if not part["name"].startswith("geometry_")]
                # Original positions use offsets .055 and .120. Keep a valid rear clearance
                # and apply a distinct layout for each member of the other-controls pair.
                offset = .086 if geometry["variant"] == "a" else .148
                brace(geometry, geometry["seat_contact"]["y"][0] + offset, geometry["floor_z"] + .090, False)
                assert np.array_equal(furniture.features(geometry), furniture.features(asset(row)))
            assets[old_id] = geometry
            save_asset(root, geometry)
        geometry = assets[old_id]
        updated = {**row, "split":"blind", "shift":name, "source_id":row["id"], "furniture":geometry["id"]}
        g = None
        if name == "geometry":
            q,t = load_pose(ref(HERE,row)/"pose.npz")
            with np.load(ref(HERE,row)/"mesh.npz",allow_pickle=False) as mesh:
                _, g, feet = measured(body, geometry, (mesh["vertices"], mesh["joints_m"], q, t))
            assert valid(g, feet, row["lifted_side"]), row["id"]
        move_reference(root, row, updated, g)
        assert updated["reference_sha256"]["pose.npz"] == row["reference_sha256"]["pose.npz"]
        selected.append(updated)
    furniture.write(root/"references/blind.json", dict(examples=selected, shift=name))


def pose_axis(rows, body, pose, transl):
    root = HERE/"axis/pose"
    selected = []
    for index, pair_family in enumerate(dict.fromkeys(r["paired_family"] for r in rows)):
        pair_rows = [row for row in rows if row["paired_family"] == pair_family]
        a,b = [asset(next(r for r in pair_rows if r["variant"]==variant)) for variant in ("a","b")]
        for attempt in range(9):
            try:
                af,bf = create_families(body,pose,transl,a,b,a["pair_type"],1,index,768001 + attempt * 321,
                                        fixed_near=True)
                break
            except RuntimeError as exc:
                if attempt==8 or not str(exc).startswith(("Could not make a supported family","Could not make a feasible near pair")):
                    raise
        stage = f"{pair_family}_new_pose"
        for geometry,new in zip((a,b),(af[0],bf[0]),strict=True):
            save_asset(root,geometry)
            variant=geometry["variant"]
            family=f"{stage}_{variant}"
            for tag in ACTIONS:
                match = next(r for r in pair_rows if r["variant"]==variant and r["action"]==tag)
                fitted,g,feet=new[tag]
                v,j,q,t=fitted
                updated={**match, "id":f"{family}_{tag}", "family":family, "paired_family":stage,
                         "matched_id":f"{stage}_{tag}", "split":"blind", "shift":"pose", "height_mm":feet}
                if "paired_geometry_crossbar_collision" in updated:
                    crossed=measured(body,b,fitted)[1]["intersecting_triangles_by_component"]["geometry_crossbar"]
                    updated["paired_geometry_crossbar_collision"]=bool(crossed)
                assert valid(g,feet,updated["lifted_side"])
                folder=ref(root,updated)
                folder.mkdir(parents=True,exist_ok=True)
                save_pose(folder/"pose.npz",q,t)
                np.savez_compressed(folder/"mesh.npz",vertices=v,joints_m=j,faces=body.faces)
                updated.pop("reference_sha256")
                furniture.write(folder/"quality.json",dict(**updated,geometry=g))
                updated["reference_sha256"]={name:digest(folder/name)
                                             for name in ("pose.npz","mesh.npz","quality.json")}
                selected.append(updated)
    trained = {r["reference_sha256"]["pose.npz"] for r in furniture.read(HERE/"references/train.json")["examples"]}
    assert all(r["reference_sha256"]["pose.npz"] not in trained for r in selected)
    furniture.write(root/"references/blind.json",dict(examples=selected,shift="pose"))


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    rows=furniture.read(HERE/"references/train.json")["examples"]
    body=SOLVER.arms.make_builder(furniture.PROJECT).model
    pose,transl=load_pose(furniture.PROJECT/"model/seated_pose.npz")
    regular=families(rows,[selection(rows,"near")[0],selection(rows,"far")[0]])
    distant=families(rows,selection(rows,"far")[:2])
    assert len(regular)==len(distant)==16
    copy_axis("camera",regular,body)
    copy_axis("geometry",distant,body)
    pose_axis(regular,body,pose,transl)
    print("16 camera-only, 16 new-pose, and 16 geometry-only reference poses",flush=True)


if __name__=="__main__":
    main()
