"""Lock historical starts and like-for-like calibrated heel/front-foot observations."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.with_name("crossbar_diagnostic_study")
JOINT = HERE.with_name("joint_contact_study")
PROJECT = HERE.parents[2]
SELECTION = JOINT / "results/selection.json"
AUDIT = JOINT / "results/validation_failures.json"
CACHE = HERE / "diagnostic_inputs.pt"
RECEIPT = HERE / "diagnostic_inputs.json"
sys.path.insert(0, str(DIAGNOSTIC))

from run_diagnostics import LOCK, engine, load_sets
from bar_data import CACHE as PRIOR_CACHE
from bar_metrics import joint_ok, physical
from direct_model import digest, read, write
from visible_probe import LABELS, build_visibility, triangulated_observations
from azimuth.training.pose_net import pack_pose

LANDMARKS = LABELS[-4:]
PROJECTION_LIMIT_PX = 5.


def worst_failures(archive):
    """Return one largest B/C support-gap start per unique failed pose."""
    candidates = {}
    for mode in ("B", "C"):
        for seed in sorted(archive[mode], key=int):
            for identity, gap in archive[mode][seed]["highest_expected_support_gap_mm"].items():
                if identity not in candidates or gap > candidates[identity][0]:
                    candidates[identity] = (gap, mode, int(seed))
    return candidates


def archive_cases(selection, expected):
    sources = {}
    runs = {}
    for mode, results in selection["modes"].items():
        for run in results:
            selected = run["selected"]
            checkpoint = JOINT / selected["path"]
            if digest(checkpoint) != selected["sha256"]:
                raise RuntimeError(f"Selected checkpoint receipt mismatch: {checkpoint}")
            result = checkpoint.with_name("selected.json")
            rows = read(result)["val"]["cases"]
            if [row["id"] for row in rows] != expected:
                raise RuntimeError(f"Stored validation order changed: {result}")
            sources[result.relative_to(PROJECT).as_posix()] = digest(result)
            sources[checkpoint.relative_to(PROJECT).as_posix()] = digest(checkpoint)
            runs[mode, run["seed"]] = {row["id"]: row for row in rows}
    return runs, sources


def eligible(row):
    return joint_ok(row) and row["projection_px"] <= PROJECTION_LIMIT_PX


def pick_controls(runs, pairs, failing_ids):
    failing_families = {pair["family"] for pair in pairs if set(pair["pose_ids"]) & failing_ids}
    positives = [
        (row["projection_px"], identity, mode, seed)
        for mode, seed in runs
        for pair in pairs if pair["family"] in failing_families and pair["tag"] == "conflict"
        for identity in pair["pose_ids"] if identity not in failing_ids
        for row in (runs[mode, seed][identity],) if eligible(row)
    ]
    chosen = []
    if positives:
        _, identity, mode, seed = min(positives)
        chosen.append(("passing_same_family", identity, mode, seed, None))
    for family in sorted({pair["family"] for pair in pairs if pair["tag"] == "far"}):
        pair = next(pair for pair in pairs if pair["family"] == family and pair["action"] == "base")
        ids = pair["pose_ids"]

        def rank(run):
            rows = [runs[run][identity] for identity in ids]
            return (-sum(eligible(row) for row in rows), -sum(physical(row) for row in rows),
                    -sum(row["seat_supported"] for row in rows), sum(row["projection_px"] for row in rows), run)

        mode, seed = min(runs, key=rank)
        chosen.extend(("far_control", identity, mode, seed, None) for identity in ids)
    return chosen


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if CACHE.exists() or RECEIPT.exists():
        raise FileExistsError("Diagnostic inputs are immutable once locked")
    locked = read(LOCK)
    selection = read(SELECTION)
    audit = read(AUDIT)
    if digest(SELECTION) != audit["selection_sha256"] or digest(LOCK) != selection["cohort_sha256"]:
        raise RuntimeError("Archived audit, training selection and validation cohort disagree")
    pairs = locked["split"]["val"]["pairs"]
    expected = [identity for pair in pairs for identity in pair["pose_ids"]]
    pair_lookup = {identity: pair for pair in pairs for identity in pair["pose_ids"]}
    runs, sources = archive_cases(selection, expected)
    failures = worst_failures(audit["cases"])
    if len(failures) != 5:
        raise RuntimeError("Archived cohort must contain five distinct failed postures")
    examples = [("failure", identity, mode, seed, gap) for identity, (gap, mode, seed) in failures.items()]
    examples.sort(key=lambda record: expected.index(record[1]))
    examples.extend(pick_controls(runs, pairs, set(failures)))
    if len(examples) != 10 or len({record[1] for record in examples}) != len(examples):
        raise RuntimeError("Expected five distinct failures, one positive control and two far pairs")

    runtime, _, norm, _ = engine()
    data = load_sets(runtime)["val"]
    indices = [expected.index(identity) for _, identity, _, _, _ in examples]
    evidence = build_visibility(
        data, indices, range(data.tokens.shape[1]), template=runtime.body.template,
        faces=runtime.body.faces, weights=runtime.body.weights,
    )
    fitted = {mode: triangulated_observations(evidence, mode)
              for mode in ("reference", "predicted", "predicted_native")}
    torch.testing.assert_close(fitted["predicted"][1], fitted["reference"][1])
    raw_reference = (pack_pose(data.q[indices], data.t[indices]) - norm["mean"]) / norm["scale"]
    cases = []
    for n, ((kind, name, mode, seed, gap), index) in enumerate(zip(examples, indices, strict=True)):
        row = runs[mode, seed][name]
        assert data.items[index]["row"]["id"] == name
        case = dict(
            index=index, id=name, kind=kind, mode=mode, seed=seed,
            family=pair_lookup[name]["family"], pair_id=pair_lookup[name]["id"],
            pair_tag=pair_lookup[name]["tag"], layout=data.items[index]["row"]["variant"],
            look=row["look"], action=row["action"], highest_support_gap_mm=gap,
            original_pass=eligible(row), original_projection_px=row["projection_px"],
            original_physical=physical(row),
            raw_start=torch.tensor(row["raw_69"], dtype=raw_reference.dtype),
            reference_raw=raw_reference[n].clone(),
            support=torch.tensor([side in data.support[name] for side in ("left", "right")], dtype=torch.bool),
            reference_xyz=evidence.reference_xyz[n, -4:].clone(),
            oracle_valid=torch.ones(4, dtype=torch.bool),
            reference_xyz_matched=fitted["reference"][0][n, -4:].clone(),
            predicted_xyz=fitted["predicted"][0][n, -4:].clone(),
            matched_valid=fitted["reference"][1][n, -4:].clone(),
            predicted_native_xyz=fitted["predicted_native"][0][n, -4:].clone(),
            predicted_native_valid=fitted["predicted_native"][1][n, -4:].clone(),
            visibility=evidence.visible[n, :, -4:].clone(),
            framed=evidence.framed[n, :, -4:].clone(),
        )
        assert case["raw_start"].shape == case["reference_raw"].shape == (69,)
        assert all(case[key].isfinite().all() for key in (
            "raw_start", "reference_raw", "reference_xyz", "reference_xyz_matched",
            "predicted_xyz", "predicted_native_xyz",
        ))
        if kind == "failure":
            feet = row["metrics"]["feet_mm"]
            npad = max(height for height, supports in zip(feet, case["support"], strict=True) if supports)
            assert abs(npad - gap) < 1e-9 and not row["crossbar_collision"] and not row["planted"]
        cases.append(case)

    for source in (Path(__file__), LOCK, SELECTION, AUDIT, PRIOR_CACHE, DIAGNOSTIC / "visible_probe.py"):
        sources[source.relative_to(PROJECT).as_posix()] = digest(source)
    meta = dict(
        source_sha256=sources, cohort_sha256=digest(LOCK), joint_selection_sha256=digest(SELECTION),
        cached_target_definition="Furniture-frame metres, mean of the six lowest vertices per sole sample pad",
        landmark_order=list(LANDMARKS), cameras=locked["split"]["val"]["cameras"],
        shared_valid_policy="Shared ray visibility and confidence cutoff, matched triangulation for both targets",
        failure_policy="Unique failed B/C postures ordered by sealed validation index; largest archived support gap wins; ties B before C, seed ascending",
        control_policy="Lowest reprojection genuine passing start in a near failure family; one base far pair per remaining family, same checkpoint selected by joint pass, physical pass, seat pass, reprojection",
        matched_point_count=sum(int(case["matched_valid"].sum()) for case in cases),
    )
    staging = CACHE.with_suffix(".pt.part")
    torch.save(dict(meta, cases=cases), staging)
    staging.replace(CACHE)
    summaries = []
    for case in cases:
        mask = case["matched_valid"]
        error = (case["reference_xyz_matched"] - case["predicted_xyz"]).norm(dim=-1) * 1000.
        summary = {key: value for key, value in case.items() if not isinstance(value, torch.Tensor)}
        summary.update(support=case["support"].tolist(), matched_valid=mask.tolist(),
                       native_valid=case["predicted_native_valid"].tolist(),
                       visibility=case["visibility"].tolist(),
                       matched_error_mm=[float(v) if ok else None for v, ok in zip(error, mask, strict=True)])
        summaries.append(summary)
        print(case["kind"], case["id"], case["mode"], case["seed"],
              "gap", case["highest_support_gap_mm"], "matched", mask.tolist(), flush=True)
    temp = RECEIPT.with_suffix(".json.part")
    write(temp, dict(meta, inputs_sha256=digest(CACHE), cases=summaries))
    temp.replace(RECEIPT)


if __name__ == "__main__":
    main()
