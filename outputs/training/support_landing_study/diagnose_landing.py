"""Run the sealed support-information ladder on previously saved outputs."""
import argparse
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.with_name("crossbar_diagnostic_study")
sys.path.insert(0, str(DIAGNOSTIC))

from freedom import LOWER, TORSO, accepted, assess_single, replace
from run_diagnostics import LOCK, engine, load_sets, persist
from direct_model import digest, read
from azimuth.training.pose_net import pack_pose

CACHE = HERE / "diagnostic_inputs.pt"
INPUT_RECEIPT = HERE / "diagnostic_inputs.json"
RESULTS = HERE / "results"
ARMS = ("state", "height", "reference_xyz", "predicted_xyz")
TARGET_MODES = {"state": "state", "height": "height", "reference_xyz": "xyz"}


def select_information(summary):
    return next((key for key in TARGET_MODES
                 if summary[key]["recovered"] >= 3 and summary[key]["control_losses"] == 0), None)


def settings(case, arm):
    if arm == "state":
        return "state", None, None
    valid = case["matched_valid"]
    rows = case["predicted_xyz"] if arm == "predicted_xyz" else case["reference_xyz_matched"]
    return ("height" if arm == "height" else "xyz"), rows, valid


def run_case(runtime, norm, data, case):
    from landing_solver import solve
    index = case["index"]
    metadata = data.items[index]["row"]
    assert case["id"] == metadata["id"]
    raw = case["raw_start"]
    reference = (pack_pose(data.q[index:index + 1], data.t[index:index + 1])[0] -
                 norm["mean"]) / norm["scale"]
    baseline = assess_single(runtime, norm, data, index, raw)
    all_reference = assess_single(runtime, norm, data, index, reference)
    assert accepted(all_reference), case["id"]
    solutions = {}
    for arm in ARMS:
        mode, targets, valid = settings(case, arm)
        solutions[arm] = solve(runtime, norm, data, index, raw, case["support"], mode, targets, valid,
                               budget=(42, 52))
    if not bool(case["matched_valid"].all()):
        solutions["reference_xyz_full"] = solve(runtime, norm, data, index, raw, case["support"], "xyz",
                                                  case["reference_xyz"], case["oracle_valid"], budget=(42, 52))
    recovered = any(accepted(value["best"]) for value in solutions.values())
    fallback = {}
    if case["kind"] == "failure" and not recovered:
        lower = replace(raw, reference, LOWER)
        fallback["reference_lower_channels"] = assess_single(runtime, norm, data, index, lower)
        fallback["release_torso_reference_xyz"] = solve(
            runtime, norm, data, index, raw, case["support"], "xyz", case["reference_xyz"],
            case["oracle_valid"], active=tuple(sorted(LOWER + TORSO)), budget=(42, 52))
    observed = case["matched_valid"]
    target_error = ((case["predicted_xyz"] - case["reference_xyz_matched"]).norm(dim=-1) * 1000)
    report = dict(id=case["id"], index=index, kind=case["kind"], mode=case["mode"], seed=case["seed"],
                  target_valid=observed.tolist(),
                  target_error_mm=[float(value) if ok else None for value, ok in zip(target_error, observed, strict=True)],
                  baseline=baseline, reference=all_reference, arms=solutions, fallback=fallback)
    print(case["id"], case["kind"], "baseline", accepted(baseline),
          {arm: accepted(value["best"]) for arm, value in solutions.items()}, flush=True)
    return report


def run_part(part, parts):
    runtime, _, norm, _ = engine()
    data = load_sets(runtime)["val"]
    data_archive = torch.load(CACHE, weights_only=True, map_location="cpu")
    cases = data_archive["cases"]
    assert len(cases) == len({row["id"] for row in cases})
    assert sum(row["kind"] == "failure" for row in cases) == 5
    records = [run_case(runtime, norm, data, case) for case in cases[part::parts]]
    RESULTS.mkdir(exist_ok=True)
    persist(RESULTS / f"probe_part_{part}.json", dict(inputs_sha256=digest(CACHE),
            receipt_sha256=digest(INPUT_RECEIPT), cohort_sha256=digest(LOCK),
            solver_sha256=digest(HERE / "landing_solver.py"), protocol_sha256=digest(HERE / "plan.md"),
            part=part, parts=parts, cases=records))


def finish(parts):
    records = [read(RESULTS / f"probe_part_{p}.json") for p in range(parts)]
    inputs = torch.load(CACHE, weights_only=True, map_location="cpu")["cases"]
    for key in ("inputs_sha256", "receipt_sha256", "cohort_sha256", "solver_sha256", "protocol_sha256"):
        assert all(record[key] == records[0][key] for record in records)
    lookup = {}
    for expected, record in enumerate(records):
        assert record["part"] == expected and record["parts"] == parts
        assert [r["id"] for r in record["cases"]] == [r["id"] for r in inputs[expected::parts]]
        for row in record["cases"]:
            assert row["id"] not in lookup
            lookup[row["id"]] = row
    examples = [lookup[row["id"]] for row in inputs]
    failures = [x for x in examples if x["kind"] == "failure"]
    controls = [x for x in examples if x["kind"] != "failure"]
    assert len(failures) == 5 and all(not accepted(row["baseline"]) for row in failures)
    assert any(accepted(row["baseline"]) for row in controls)
    outcomes = {}
    for name in (*ARMS, "reference_xyz_full"):
        def passes(row):
            fallback = "reference_xyz" if name == "reference_xyz_full" else name
            return accepted(row["arms"].get(name, row["arms"][fallback])["best"])
        outcomes[name] = dict(recovered=sum(passes(row) for row in failures),
                              controls=sum(passes(row) for row in controls),
                              control_losses=sum(accepted(row["baseline"]) and not passes(row) for row in controls),
                              recovered_ids=[row["id"] for row in failures if passes(row)])
    pick = select_information(outcomes)
    if pick is None and outcomes["reference_xyz_full"]["recovered"] >= 3 and not outcomes["reference_xyz_full"]["control_losses"]:
        pick = "reference_xyz_full"
    result = dict({k: value for k, value in records[0].items() if k.endswith("sha256")},
                  selected=pick, summary=outcomes, cases=examples)
    persist(RESULTS / "diagnosis.json", result)
    print("analysis locked", pick, outcomes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "finish"))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=3)
    args = parser.parse_args()
    assert 0 <= args.part < args.parts
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "run":
        run_part(args.part, args.parts)
    else:
        finish(args.parts)
