"""Aggregate fixed-view external diagnostics without mixing them into synthetic scores."""

import argparse
from statistics import mean

from prepare_behave import ROOT, read_json, write_json


def summarize(stage, seed):
    cohort = sorted((ROOT/"behave_cases").glob("behave_Date03_*"))
    if len(cohort) != 8:
        raise ValueError(f"Expected all eight sampled frames, got {len(cohort)}")
    rows = []
    reference = []
    for sample in cohort:
        record = read_json(sample/f"evaluation_{seed}_{stage}.json")
        assert record["seed"] == seed and record["stage"] == stage
        registration = read_json(sample/"case/registration.json")
        cameras = read_json(sample/"case/cameras.json")
        assert len(cameras) == 3 and len({r["id"] for r in cameras}) == 3
        assert all((sample/"case"/r["image"]).is_file() for r in cameras)
        assert read_json(sample/"furniture/furniture.json")["id"] == registration["furniture"]
        alignment = read_json(sample/"alignment.json")
        reference.extend(c["human_iou"] for c in alignment["projected_mask_iou"])
        assert all(len(row["raw_69"]) == 69 and len(row["projected_person_mask_iou"]) == 3
                   for row in record["results"].values())
        rows.append(record["results"])
    keys = list(rows[0])
    assert all(list(f) == keys for f in rows)
    groups = {}
    for key in keys:
        measurements = [sample[key] for sample in rows]
        seats = [v["seat_gap_mm"] for v in measurements if v["seat_gap_mm"] is not None]
        silhouette = [score for v in measurements for score in v["projected_person_mask_iou"]]
        groups[key] = dict(
            projected_silhouette_iou=mean(silhouette),
            estimated_floor_penetrations=sum(v["whole_body_floor_depth_mm"]>.1 for v in measurements),
            estimated_floor_mean_penetration_mm=mean(v["whole_body_floor_depth_mm"] for v in measurements),
            estimated_seat_below_5_mm=sum(-.1<=v<=5. for v in seats),
            approximate_proxy_collision_free=sum(v["collision_free_on_proxy"] for v in measurements),
        )
    data = dict(stage=stage, seed=seed, sequence_count=2, subject_count=1, unique_frames=len(cohort),
                sampled_cameras_per_frame=3, dataset="BEHAVE Date03 Sub03 chairwood_sit and stool_sit, four frames each",
                projected_fitted_reference_smplh_iou=mean(reference), groups=groups,
                evaluation_scope="Repeat frames of one adult, with up to three views each, only one seed. Published camera transforms,"
                                 " fitted official reference SMPL-H mesh. Floor and chair boxes estimated, no strict contact accuracy claim.")
    write_json(ROOT/f"behave_{stage}_summary.json",data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("frozen","pilot","formal"))
    p.add_argument("--seed",type=int,default=343702)
    args=p.parse_args()
    print(summarize(args.stage,args.seed),flush=True)
