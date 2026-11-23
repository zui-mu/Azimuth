"""Replay validation-frozen joint-contact heads on the historical 128 triplets."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import monotonic, sleep

import torch

HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.with_name("crossbar_diagnostic_study")
sys.path.insert(0, str(DIAGNOSTIC))
from heldout_geometry import EXPECTED_PAIRS, INPUT_RECEIPT, INPUTS, ORIGINAL_EVALUATION, load_inputs
from run_diagnostics import LOCK, SEEDS, cached_inference, digest, engine, make_geometry_probe, persist, read
from bar_data import frozen_source, matched, parent
from bar_metrics import joint_ok, measure, physical, short
from azimuth.collision import TRIANGLE_TOLERANCE_M

RESULTS = HERE / "results"
SELECTION = RESULTS / "selection.json"
PROTOCOL = RESULTS / "protocol.json"
OUTPUT = RESULTS / "replay.json"
MODES = ("A", "B", "C")
DEEP_FLOOR_MM = 5.0
FLOOR_LIMIT_MM = TRIANGLE_TOLERANCE_M * 1000
REPLAY_CHECKS = {
    "physical": physical,
    "joint": joint_ok,
    "action": lambda row: row["metrics"]["good"],
    "crossbar_clear": lambda row: not row["crossbar_collision"],
    "no_floor": lambda row: row["floor_hit"] <= FLOOR_LIMIT_MM,
    "no_deep_floor": lambda row: row["floor_hit"] <= DEEP_FLOOR_MM,
    "seat": lambda row: row["seat_supported"],
    "planted": lambda row: row["planted"],
}


def checkpoint_path(relative):
    path = (HERE / relative).resolve()
    if not path.is_relative_to(RESULTS):
        raise ValueError(f"Checkpoint must stay in the current study results: {relative}")
    return path


def load_selection(wait_seconds):
    deadline = monotonic() + wait_seconds
    while not SELECTION.is_file():
        if monotonic() >= deadline:
            raise TimeoutError(f"Awaiting completed validation lock: {SELECTION}")
        sleep(3.0)
    snapshot = digest(SELECTION)
    lock = read(SELECTION)
    assert snapshot == digest(SELECTION)
    assert lock["cohort_sha256"] == digest(LOCK)
    assert lock["protocol_sha256"] == digest(PROTOCOL)
    assert set(lock["modes"]) == set(MODES)
    runs = {}
    for mode in MODES:
        by_seed = {row["seed"]: row for row in lock["modes"][mode]}
        assert len(lock["modes"][mode]) == len(by_seed) == len(SEEDS)
        assert set(by_seed) == set(SEEDS)
        for trial in by_seed.values():
            assert trial["mode"] == mode
            assert trial["protocol_sha256"] == lock["protocol_sha256"]
            assert trial["selected"]["step"] in (120, 240, 360)
            selected = trial["selected"]
            assert digest(checkpoint_path(selected["path"])) == selected["sha256"]
            assert digest(checkpoint_path(trial["final_path"])) == trial["final_sha256"]
        runs[mode] = by_seed
    for seed in SEEDS:
        assert len({(runs[mode][seed]["initial_sha256"], runs[mode][seed]["schedule_sha256"],
                     runs[mode][seed]["parent_sha256"]) for mode in MODES}) == 1
    return snapshot, lock, runs


def case_key(row):
    return row["id"], row["look"]


def transition_counts(before_flags, after_flags):
    pairs = list(zip(before_flags, after_flags, strict=True))
    return {
        "gained": sum(not old and new for old, new in pairs),
        "lost": sum(old and not new for old, new in pairs),
        "kept_pass": sum(old and new for old, new in pairs),
        "kept_fail": sum(not old and not new for old, new in pairs),
    }


def transitions(before, after, pair_groups):
    assert [case_key(row) for row in before] == [case_key(row) for row in after]
    flags = {
        key: ([bool(check(row)) for row in before], [bool(check(row)) for row in after])
        for key, check in REPLAY_CHECKS.items()
    }
    summaries = {key: transition_counts(*state) for key, state in flags.items()}
    paired = {
        name: {
            key: transition_counts((old[a] and old[b] for a, b in pairs),
                                   (new[a] and new[b] for a, b in pairs))
            for key in ("physical", "joint")
            for old, new in (flags[key],)
        }
        for name, pairs in pair_groups.items()
    }
    bar_before, bar_after = flags["crossbar_clear"]
    cleared = [i for i in range(len(before)) if not bar_before[i] and bar_after[i]]
    new = [case_key(after[i]) for i in range(len(before)) if bar_before[i] and not bar_after[i]]
    details = {
        "count": len(cleared),
        "physical_pass": sum(flags["physical"][1][i] for i in cleared),
        "joint_pass": sum(flags["joint"][1][i] for i in cleared),
        "seat_new_failure": sum(flags["seat"][0][i] and not flags["seat"][1][i] for i in cleared),
        "floor_new_failure": sum(flags["no_floor"][0][i] and not flags["no_floor"][1][i] for i in cleared),
        "cases": [case_key(after[i]) for i in cleared],
    }
    seat_losses = [
        dict(id=new_row["id"], look=new_row["look"], old_gap_mm=old_row["seat_gap_mm"],
             new_gap_mm=new_row["seat_gap_mm"], old_floor_hit_mm=old_row["floor_hit"],
             new_floor_hit_mm=new_row["floor_hit"], crossbar_cleared=i in cleared)
        for i, (old_row, new_row) in enumerate(zip(before, after, strict=True))
        if old_row["seat_supported"] and not new_row["seat_supported"]
    ]
    return dict(samples=summaries, paired=paired, cleared_crossbar=details,
                introduced_crossbar=new, newly_failed_seats=seat_losses)


@torch.no_grad()
def assess(runtime, norm, data, model):
    values = model(data.tokens)
    assert values.shape == (128, 69) and torch.isfinite(values).all()
    fixed = cached_inference(data.tokens, values)

    def predictor(tokens):
        if len(tokens) == 1 or torch.equal(tokens, data.tokens):
            return fixed(tokens)
        return model(tokens)

    report = measure(runtime, predictor, norm, data, counterfactual=True)
    cases = report["cases"]
    assert len(cases) == len({case_key(row) for row in cases}) == 128
    assert all(len(row["raw_69"]) == 69 for row in cases)
    summary = dict(short(report), deep_floor=sum(row["floor_hit"] > DEEP_FLOOR_MM for row in cases),
                   any_floor=sum(row["floor_hit"] > FLOOR_LIMIT_MM for row in cases),
                   seat_fail=sum(not row["seat_supported"] for row in cases),
                   planted_fail=sum(not row["planted"] for row in cases),
                   crossbar_hits=sum(row["crossbar_collision"] for row in cases))
    return dict(report, summary=summary)


def main(wait_seconds):
    if not SELECTION.is_file():
        print("waiting for", SELECTION.relative_to(HERE), flush=True)
    lock_sha, lock, runs = load_selection(wait_seconds)
    print("checkpoint lock verified", lock_sha, flush=True)
    assert INPUTS.is_file() and INPUT_RECEIPT.is_file(), "Use the archived historical receipt and cache"
    original = read(ORIGINAL_EVALUATION)
    runtime, source, norm, locator = engine()
    data = load_inputs(runtime, locator, original)
    assert data.tokens.shape[:2] == (128, 3)
    expected = [(row["id"], row["look"]) for row in original["representatives"]["previous_B"]["cases"]]
    assert [(row["row"]["id"], row["look"]) for row in data.items] == expected
    pair_groups = {tag: pairs.tolist() for tag, pairs in matched(data).items()}
    assert {tag: len(pairs) for tag, pairs in pair_groups.items()} == EXPECTED_PAIRS
    print("archived inputs verified", digest(INPUTS), len(data.items), EXPECTED_PAIRS, flush=True)
    parent_lock, _ = parent()
    records = {}
    for seed in SEEDS:
        baseline_model, old_sha = frozen_source(runtime, source, norm, seed, parent_lock)
        baseline = assess(runtime, norm, data, baseline_model)
        expected_baseline = original["seeds"][str(seed)]["previous_B"]["selected"]
        counts = ("pair_joint", "pair_physical", "bar", "action", "physical", "joint")
        assert all(baseline["summary"][key] == expected_baseline[key] for key in counts), (
            seed, baseline["summary"], expected_baseline)
        baseline["weight_sha256"] = old_sha
        groups = {"previous_B": baseline}
        print(seed, "previous_B", baseline["summary"], flush=True)
        for mode in MODES:
            trial = runs[mode][seed]
            checkpoint = trial["selected"]
            model, parent_sha = make_geometry_probe(runtime, source, norm, seed, "base", parent_lock)
            assert parent_sha == trial["parent_sha256"] == old_sha
            path = checkpoint_path(checkpoint["path"])
            assert digest(path) == checkpoint["sha256"]
            model.head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            report = assess(runtime, norm, data, model.eval().requires_grad_(False))
            report.update(step=checkpoint["step"], weight_sha256=checkpoint["sha256"],
                          changes_vs_previous_B=transitions(baseline["cases"], report["cases"], pair_groups))
            if mode != "A":
                report["changes_vs_A"] = transitions(groups["A"]["cases"], report["cases"], pair_groups)
            groups[mode] = report
            print(seed, mode, checkpoint["step"], report["summary"], flush=True)
        records[str(seed)] = groups
    assert digest(SELECTION) == lock_sha
    result = dict(selection_sha256=lock_sha, protocol_sha256=lock["protocol_sha256"],
                  cohort_sha256=lock["cohort_sha256"], cache_sha256=digest(INPUTS),
                  receipt_sha256=digest(INPUT_RECEIPT), replay_sha256=digest(Path(__file__)),
                  samples=128, pairs=EXPECTED_PAIRS,
                  historical=True, seeds=records)
    persist(OUTPUT, result)
    print("saved", OUTPUT.relative_to(HERE), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=int, default=1200)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main(parser.parse_args().wait_seconds)
