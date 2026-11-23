"""Count which checks fail even after the B-layout mesh clears its crossbar."""
from collections import Counter

import torch

from run_joint import HERE, LOCK, RESULTS
from bar_data import CACHE
from direct_model import digest, read, write


def flags(case):
    failures = []
    if not case["metrics"]["good"]:
        failures.append("action")
    if case["floor_hit"] > .1:
        failures.append("floor")
    if case["furniture_hit"] > .1 or case["intersecting_triangles"] > 0 or case["enclosed"]:
        failures.append("furniture")
    if not case["seat_supported"]:
        failures.append("seat")
    if not case["planted"]:
        failures.append("support")
    if case["action"] in ("left", "right"):
        feet = case["metrics"]["feet_mm"]
        side = int(case["action"] == "right")
        if feet[side] - feet[1-side] < 8.:
            failures.append("lift")
    return failures


def main():
    selection = RESULTS / "selection.json"
    lock = read(selection)
    b_layouts = {row["pose_ids"][1] for row in read(LOCK)["split"]["val"]["pairs"] if row["tag"] == "conflict"}
    assert len(b_layouts) == 8
    support = torch.load(CACHE, weights_only=True, map_location="cpu")["val"]["support"]
    audit = {}
    for mode, trials in lock["modes"].items():
        audit[mode] = {}
        for trial in trials:
            location = (HERE / trial["selected"]["path"]).parent
            cases = [r for r in read(location / "selected.json")["val"]["cases"] if r["id"] in b_layouts]
            assert len(cases) == 8
            clear = {r["id"]: flags(r) for r in cases if not r["crossbar_collision"]}
            failed_support = [
                r for r in cases
                if r["id"] in clear and "support" in clear[r["id"]]
            ]
            highest_support_gap = {
                r["id"]: max(r["metrics"]["feet_mm"][side == "right"] for side in support[r["id"]])
                for r in failed_support
            }
            audit[mode][str(trial["seed"])] = dict(
                clears=len(clear), clears_with_all_checks=sum(not reasons for reasons in clear.values()),
                clear_case_failures=clear,
                highest_expected_support_gap_mm=highest_support_gap,
                remaining=Counter(k for reasons in clear.values() for k in reasons),
                combinations=Counter("+".join(reasons) for reasons in clear.values() if reasons),
            )
    write(RESULTS / "validation_failures.json", dict(selection_sha256=digest(selection), cases=audit))
    for mode, trials in audit.items():
        for seed, row in trials.items():
            print(mode, seed, row["clears"], row["clears_with_all_checks"], dict(row["remaining"]), flush=True)


if __name__ == "__main__":
    main()
