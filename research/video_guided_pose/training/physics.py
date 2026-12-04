"""Optional offline scoring in the separately configured frozen verifier process."""

import argparse
from pathlib import Path

import torch

from azimuth.body import load_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..model.predict import load_asset_paths


def main():
    from interaction_generation import acceptance
    from interaction_generation.p5c_batch_yield import OPTIONS, load_body, load_cad, load_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "predictions", "assets", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda v: Path(v).resolve())
    args = parser.parse_args()
    torch.set_num_threads(2)
    assets = load_asset_paths(args.assets, ("cad", "template"))
    model, items, _ = load_inputs(assets["template"])
    cad, identity = load_cad(next(row for row in items if row["id"] == "table_variant"))
    if identity["file_sha256"] != sha256(assets["cad"]):
        raise ValueError("Frozen physics geometry differs from the experiment CAD")
    body, _ = load_body(model, "neutral")
    verifier = acceptance.StaticVerifier(body, **OPTIONS)
    rows, ledger = {}, {}
    for case in read_json(args.dataset / "split.json")["cases"]:
        ident = case["pose_id"]
        graph = read_json(args.dataset / "supervision" / ident / "supervision.json")["declared_graph"]
        rows[ident], ledger[ident] = {}, {}
        for arm, pose in (("G1", args.dataset / "runtime" / ident / "g1/coarse_pose.npz"),
                          ("N1", args.predictions / ident / "pose.npz")):
            if not pose.is_file():
                continue
            q, t = load_pose(pose)
            report = verifier.evaluate(q, t, cad, graph)
            rows[ident][arm] = dict(strict=report["status"], cad_pairs=report["cad"]["surface_pair_count"],
                                    cad_inside_body_vertices=report["cad"]["inside_body_vertices"],
                                    self_pairs=report["self_intersection"]["new_pair_count"],
                                    static_support=report["checks"]["support"], ground_min_mm=report["ground_min_mm"])
            ledger[ident][arm] = report
    write_json(args.output, dict(rows=rows, full=ledger, verifier_sha256=sha256(Path(acceptance.__file__))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
