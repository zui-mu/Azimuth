"""Post-run paired choice audit; never used by inference or candidate selection."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from azimuth.geometry import reconstruct_joint
from calibrated_pose.candidate_b import candidate_costs, choose
from calibrated_pose.contract import ObservationContract
from calibrated_pose.eval26 import ROSTER, RUN
from video_guided_pose.observations.keypoints import POINT_NAMES, load_observations


def audit(ledger, output):
    rows = [json.loads(line) for line in Path(ledger).read_text(encoding="utf-8").splitlines() if line.strip()]
    decisions = []
    consistency = Counter()
    for row in rows:
        case = row["case"]
        cameras, uv, confidence, valid = load_observations(
            RUN / case / "observations/observations.json", expected_views=3)
        contract = ObservationContract.identity(cameras, uv, confidence, valid)
        for index, name in enumerate(POINT_NAMES):
            visible = [(camera, contract.uv_px[i, index]) for i, camera in enumerate(cameras)
                       if contract.effective_valid()[i, index]]
            weights = {camera.id: float(contract.final_reliability[i, index])
                       for i, camera in enumerate(cameras) if contract.effective_valid()[i, index]}
            pixels = {camera.id: pixel for camera, pixel in visible}
            captured = {}

            def capture(candidates, observations, observation_weights):
                captured["candidates"] = candidates
                captured["choice"] = choose(candidates, observations, observation_weights)
                return captured["choice"]

            a = reconstruct_joint(cameras, pixels, 2.5, 9.0, observation_weights=weights)
            b = reconstruct_joint(cameras, pixels, 2.5, 9.0, observation_weights=weights,
                                  pair_policy=capture)
            candidates = captured.get("candidates", [])
            max_votes = max((len(item["votes"]) for item in candidates), default=0)
            tied = sum(len(item["votes"]) == max_votes for item in candidates)
            category = ("three_vote" if max_votes == 3 else
                        "two_view_only" if len(visible) == 2 else
                        "two_vote_tie" if max_votes == 2 and tied > 1 else "other")
            identical = (a["status"] == b["status"] and a["support"] == b["support"]
                         and a["point_m"] == b["point_m"])
            consistency[(category, "identical" if identical else "changed")] += 1
            if not identical or category == "two_vote_tie":
                costs = candidate_costs(candidates, visible, weights) if candidates else []
                a_index = max(range(len(candidates)), key=lambda i: candidates[i]["score"]) if candidates else None
                b_index = captured.get("choice")
                if b_index is None:
                    b_index = a_index
                errors = {}
                for arm in ("A", "B"):
                    item = next(obs for obs in row["arms"][arm]["observation"]["rows"]
                                if obs["joint"] == name)
                    errors[arm] = item["error_mm"]
                decisions.append({
                    "case": case, "split": row["split"], "joint": name, "category": category,
                    "changed": not identical, "a_support": "+".join(a["support"]),
                    "b_support": "+".join(b["support"]), "a_error_mm": errors["A"],
                    "b_error_mm": errors["B"], "a_pair": costs[a_index] if a_index is not None else None,
                    "b_pair": costs[b_index] if b_index is not None else None,
                    "confidence_cost_max_possible": 0.001,
                })
    summary = {f"{category}_{state}": count for (category, state), count in sorted(consistency.items())}
    output = Path(output)
    (output / "pair-audit.json").write_text(json.dumps({"counts": summary, "decisions": decisions}, indent=2),
                                           encoding="utf-8")
    with (output / "pair-audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "split", "joint", "category", "changed",
                                                       "a_support", "b_support", "a_error_mm", "b_error_mm",
                                                       "a_pair", "b_pair"])
        writer.writeheader()
        for item in decisions:
            writer.writerow({key: json.dumps(item[key], ensure_ascii=False) if isinstance(item[key], dict)
                             else item[key] for key in writer.fieldnames})
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.ledger, args.output)))


if __name__ == "__main__":
    main()
