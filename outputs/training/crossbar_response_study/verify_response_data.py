"""Verify response data against older captures and recompute paired collision labels."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name("local_contact_study")
sys.path.insert(0, str(PRIOR))
from data_validation import dataset
from build_contact import SOLVER, furniture, valid
from azimuth.collision import assess_mesh


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def signed_dimensions(asset):
    return tuple(sorted(tuple(box["min"]+box["max"]) for box in asset["collision_boxes"]))


def camera_values(camera):
    return str((camera["K"], camera["R"], camera["t"]))


def older_partitions():
    roots = [path for path in HERE.parent.iterdir() if path.is_dir() and path != HERE]
    roots += [PRIOR / "pilot", *(PRIOR / "axis" / name for name in ("camera", "pose", "geometry"))]
    fields = {key: set() for key in ("pair_family", "pose", "geometry", "camera")}
    coverage = {"references": 0, "furniture": 0, "camera_receipts": 0}
    for root in roots:
        for path in (root / "references").glob("*.json"):
            document = read(path)
            rows = document.get("examples", []) if isinstance(document, dict) else []
            if not rows:
                continue
            coverage["references"] += 1
            for row in rows:
                fields["pair_family"].update(row[key] for key in ("paired_family", "family") if key in row)
                pose = row.get("reference_sha256", {}).get("pose.npz")
                if pose:
                    fields["pose"].add(pose)
        for path in (root / "furniture").glob("*/furniture.json"):
            asset = read(path)
            if "collision_boxes" in asset:
                fields["geometry"].add(signed_dimensions(asset))
                coverage["furniture"] += 1
        for path in (root / "captures").glob("*.json"):
            document = read(path)
            rigs = document.get("rigs", {}) if isinstance(document, dict) else {}
            if isinstance(rigs, dict) and all(isinstance(items, list) for items in rigs.values()):
                cameras = [cam for rig in rigs.values() for cam in rig
                           if isinstance(cam, dict) and all(key in cam for key in ("K", "R", "t"))]
                if cameras:
                    coverage["camera_receipts"] += 1
                fields["camera"].update(map(camera_values, cameras))
    assert all(coverage.values())
    return fields, coverage


def run():
    report, keys = dataset(HERE, "blind", 64, 3)
    captures = read(HERE / "captures/blind.json")
    refs = read(HERE / "references/blind.json")["examples"]
    assets = {name: furniture.geometry(HERE / "furniture" / name) for name in captures["rigs"]}
    keys["geometry"] = set(map(signed_dimensions, assets.values()))
    history, coverage = older_partitions()
    overlap = {key: len(values & history[key]) for key, values in keys.items()}
    assert not any(overlap.values()), overlap
    body = SOLVER.arms.make_builder(furniture.PROJECT).model
    pairs = {}
    for row in refs:
        pairs.setdefault(row["matched_id"], {})[row["variant"]] = row
    recomputed = Counter()
    evidence = {}
    for name,pair in pairs.items():
        a,b = pair["a"],pair["b"]
        for row in (a,b):
            path = HERE / "references/cases" / row["id"] / "reference/mesh.npz"
            with np.load(path, allow_pickle=False) as stored:
                vertices, faces = stored["vertices"], stored["faces"]
            asset = assets[row["furniture"]]
            checks = assess_mesh(vertices, faces, asset, body.template)
            feet = {side: min(gaps.values()) for side,gaps in checks["feet_gap_mm"].items()}
            assert valid(checks, feet, row["lifted_side"]), row["id"]
            recomputed["valid_reference"] += 1
            if row is a:
                alt = assess_mesh(vertices, faces, assets[b["furniture"]], body.template)
                hits = alt["intersecting_triangles_by_component"]["geometry_crossbar"]
                assert bool(hits) == row["paired_geometry_crossbar_collision"], row["id"]
                if row["pair_type"] == "far":
                    assert not hits
                else:
                    recomputed["near_conflict"] += bool(hits)
                evidence[name] = {"pair_type": row["pair_type"], "crossbar_hit_triangles": hits}
        for look in ("plain", "varied"):
            paths = [HERE / "captures" / look / "cases" / row["id"] / "views" for row in (a,b)]
            assert read(paths[0] / "cameras.json") == read(paths[1] / "cameras.json")
            for row,path in zip((a,b), paths, strict=True):
                registration = read(path / "registration.json")
                assert registration["furniture"] == row["furniture"]
                assert registration["world_from_furniture"] == np.eye(4).tolist()
    assert recomputed["valid_reference"] == 64
    assert recomputed["near_conflict"] == report["paired_counts"]["near_conflict"]
    assert report["paired_counts"]["near"] == report["paired_counts"]["far"] == 16
    result = dict(report, recomputed=dict(recomputed), prior_overlap=overlap, prior_coverage=coverage, pairs=evidence)
    furniture.write(HERE / "blind_data_validation.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "pairs"}, indent=2), flush=True)


if __name__ == "__main__":
    run()

