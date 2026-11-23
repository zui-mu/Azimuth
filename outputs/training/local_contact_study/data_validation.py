"""Verify contact dataset receipts, control semantics and intended split overlap."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from build_contact import ACTIONS, HERE, PILOT, SPLITS, digest, furniture, valid


def dataset(root, split, poses, n_views):
    manifest = root / "references" / f"{split}.json"
    rows = furniture.read(manifest)["examples"]
    photos = furniture.read(root/"captures"/f"{split}.json")
    assert len(rows) == poses
    assert len({row["id"] for row in rows}) == poses
    assert len(photos["images"]) == poses * n_views * 2
    assert photos["manifest"] == digest(manifest)
    assert photos["projection_max_px"] < .01
    assert all(len(rig) == n_views for rig in photos["rigs"].values())
    assert all(digest(root/image) == expected for image,expected in photos["images"].items())
    assets = {name:furniture.geometry(root/"furniture"/name) for name in photos["rigs"]}
    paired = {}
    for row in rows:
        folder = root/"references/cases"/row["id"]/"reference"
        assert set(row["reference_sha256"]) == {"pose.npz","mesh.npz","quality.json"}
        assert all(digest(folder/name) == expected for name, expected in row["reference_sha256"].items())
        geom = furniture.read(folder/"quality.json")["geometry"]
        assert valid(geom, row["height_mm"], row["lifted_side"])
        assert row["furniture"] in assets
        paired.setdefault(row["matched_id"],[]).append(row)
    counts = Counter()
    movement = []
    for key, group in paired.items():
        assert len(group) == 2 and {r["variant"] for r in group} == {"a","b"}
        a,b = sorted(group,key=lambda row:row["variant"])
        assert (a["action"], a["pair"], a["paired_family"]) == (b["action"], b["pair"], b["paired_family"])
        by_asset = [assets[r["furniture"]] for r in (a,b)]
        assert np.array_equal(*[furniture.features(asset) for asset in by_asset])
        assert by_asset[0]["collision_boxes"] != by_asset[1]["collision_boxes"]
        counts[a["pair_type"]] += 1
        if a["pair_type"] == "far":
            assert a["reference_sha256"]["pose.npz"] == b["reference_sha256"]["pose.npz"]
            assert not a["paired_geometry_crossbar_collision"]
        elif a["paired_geometry_crossbar_collision"]:
            assert a["reference_sha256"]["pose.npz"] != b["reference_sha256"]["pose.npz"]
            counts["near_conflict"] += 1
            ankles = []
            for row in (a,b):
                path=root/"references/cases"/row["id"]/"reference/mesh.npz"
                with np.load(path, allow_pickle=False) as mesh:
                    ankles.append(mesh["joints_m"][[7,8]])
            movement.append(float(np.linalg.norm(ankles[1]-ankles[0], axis=-1).max()*1000.))
            assert movement[-1] >= 20.

    def keys(cam):
        return str((cam["K"],cam["R"],cam["t"]))
    partitions = {
        "pair_family": {r["paired_family"] for r in rows},
        "pose": {r["reference_sha256"]["pose.npz"] for r in rows},
        "geometry": {str(a["collision_boxes"]) for a in assets.values()},
        "camera": {keys(c) for rig in photos["rigs"].values() for c in rig},
    }
    return dict(poses=poses,photos=len(photos["images"]),maximum_projection_error_px=photos["projection_max_px"],
                paired_families=len(partitions["pair_family"]),assets=len(assets),paired_counts=dict(counts),
                matched_changed_ankle_mm=(float(min(movement)),float(np.median(movement)),float(max(movement)))
                if movement else None), partitions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--without-probes",action="store_true")
    args=parser.parse_args()
    root = HERE/"pilot" if args.pilot else HERE
    expected=PILOT if args.pilot else SPLITS
    records, partitions={},{}
    for split, (pairs,n,_) in expected.items():
        records[split],partitions[split]=dataset(root,split,pairs*n*2*len(ACTIONS),6 if split=="train" else 3)
        print(split,records[split],flush=True)
    for a in partitions:
        for b in partitions:
            if a==b:
                continue
            assert all(not (partitions[a][k] & partitions[b][k]) for k in partitions[a]), (a,b)
    if not args.pilot and not args.without_probes:
        for axis in ("camera","pose","geometry"):
            report, axes=dataset(root/"axis"/axis,"blind",16,3)
            joint={k: len(v & partitions["train"][k]) for k,v in axes.items()}
            assert bool(joint["pose"]) == (axis!="pose")
            assert bool(joint["geometry"]) == (axis!="geometry")
            assert bool(joint["camera"]) == (axis!="camera")
            records[f"axis_{axis}"]=dict(**report,train_overlap=joint)
            print(axis,records[f"axis_{axis}"],flush=True)
    furniture.write(root/"data_validation.json",records)


if __name__ == "__main__":
    main()

