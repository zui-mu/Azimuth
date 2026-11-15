"""Audit selected nonadjacent body-part surface intersections in Blender.

This is a targeted pose-quality check, not a complete anatomical validity test.
It excludes adjacent topology, head internals and same-hand finger contacts.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def triangle_pairs_intersect(first, second, tolerance=1e-8):
    """Separating-axis test including coplanar triangle edge normals."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 3 or first.shape[1:] != (3, 3):
        raise ValueError("Expected matching N x 3 x 3 triangle arrays")
    if not len(first):
        return np.empty(0, dtype=bool)
    edges_a = np.roll(first, -1, axis=1) - first
    edges_b = np.roll(second, -1, axis=1) - second
    normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    axes = np.concatenate((normal_a[:, None], normal_b[:, None],
                           np.cross(edges_a[:, :, None], edges_b[:, None]).reshape(-1, 9, 3),
                           np.cross(edges_a, normal_a[:, None]),
                           np.cross(edges_b, normal_b[:, None])), axis=1)
    lengths = np.linalg.norm(axes, axis=-1, keepdims=True)
    axes = axes / np.maximum(lengths, 1e-15)
    projected_a = np.einsum("nvc,nac->nva", first, axes)
    projected_b = np.einsum("nvc,nac->nva", second, axes)
    overlap = ((projected_a.min(axis=1) <= projected_b.max(axis=1) + tolerance)
               & (projected_b.min(axis=1) <= projected_a.max(axis=1) + tolerance))
    return overlap.all(axis=1)


REGIONS = {
    "torso": [0, 3, 6, 9, 12, 13, 14],
    "left_upper_arm": [16], "left_forearm": [18], "left_hand": [20, *range(25, 40)],
    "right_upper_arm": [17], "right_forearm": [19], "right_hand": [21, *range(40, 55)],
    "left_thigh": [1], "left_calf": [4], "left_foot": [7, 10],
    "right_thigh": [2], "right_calf": [5], "right_foot": [8, 11],
    "head": [15, 22, 23, 24],
}


def checked_region_pairs():
    pairs = set()
    for side, other in (("left", "right"), ("right", "left")):
        for part in ("forearm", "hand"):
            a = f"{side}_{part}"
            targets = ["torso", "left_thigh", "right_thigh", "left_calf", "right_calf"]
            targets += [f"{other}_{other_part}" for other_part in ("upper_arm", "forearm", "hand")]
            for b in targets:
                pairs.add(tuple(sorted((a, b))))
        for a in ("thigh", "calf", "foot"):
            for b in ("thigh", "calf", "foot"):
                pairs.add(tuple(sorted((f"{side}_{a}", f"{other}_{b}"))))
    return pairs


def assess_surfaces(vertices, faces, weights):
    from mathutils.bvhtree import BVHTree

    vertices, faces = np.asarray(vertices), np.asarray(faces)
    names = list(REGIONS)
    region_weights = np.stack([weights[:, ids].sum(axis=1) for ids in REGIONS.values()], axis=1)
    face_region = region_weights[faces].mean(axis=1).argmax(axis=1)
    allowed = checked_region_pairs()
    tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True, epsilon=0.0)
    candidates, tags = [], []
    for first, second in tree.overlap(tree):
        if first >= second or np.intersect1d(faces[first], faces[second]).size:
            continue
        region_pair = tuple(sorted((names[face_region[first]], names[face_region[second]])))
        if region_pair not in allowed:
            continue
        candidates.append((first, second))
        tags.append(" / ".join(region_pair))
    counts = Counter()
    examples = []
    if candidates:
        indices = np.asarray(candidates)
        hits = triangle_pairs_intersect(vertices[faces[indices[:, 0]]], vertices[faces[indices[:, 1]]])
        for pair, tag, hit in zip(candidates, tags, hits):
            if hit:
                counts[tag] += 1
                if len(examples) < 50:
                    examples.append({"faces": list(map(int, pair)), "regions": tag,
                                     "center_m": vertices[faces[list(pair)]].mean(axis=(0, 1)).tolist()})
    return {"targeted_surface_pair_intersections": sum(counts.values()),
            "by_region_pair": dict(sorted(counts.items())), "examples": examples,
            "candidate_pairs": len(candidates), "vertices": len(vertices), "faces": len(faces),
            "bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    with np.load(args.project / "model/smplx/SMPLX_NEUTRAL.npz", allow_pickle=False) as source:
        weights = source["weights"]
    paths = [args.geometry / f"{name}.npz" for name in args.ids] if args.ids else sorted(
        path for path in args.geometry.glob("*.npz") if not path.stem.endswith("_pose"))
    results = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            results[path.stem] = assess_surfaces(archive["vertices"], archive["faces"], weights)
        print(path.stem, results[path.stem]["by_region_pair"], flush=True)
    report = {"method": "BVH candidates, shared-vertex exclusion, skinning-region pairs, triangle separating axes",
              "scope": "forearm/hand versus torso/legs/opposite arms; opposite-leg regions",
              "not_checked": "head internals, same-hand fingers, adjacent upper-arm/torso seam and all other region pairs",
              "poses": results,
              "all_targeted_pairs_clear": all(row["targeted_surface_pair_intersections"] == 0 for row in results.values())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RESULT " + json.dumps({"poses": len(results), "clear": report["all_targeted_pairs_clear"]}), flush=True)


if __name__ == "__main__":
    main()
