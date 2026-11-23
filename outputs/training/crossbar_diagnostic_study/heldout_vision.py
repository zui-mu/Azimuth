"""Replay validation-selected vision checkpoints on previously held-out captures."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, sleep

import torch

from run_diagnostics import (
    HERE, LOCK, MODES, PRIOR, RESULTS, SEEDS, VISUAL_MODES, VisualHead,
    digest, engine, evaluate, freeze_features, load_trials, make_geometry_probe,
    persist, read, visualize_metrics,
)
from bar_data import matched, materialize
from bar_metrics import joint_ok, physical
from visible_probe import build_visibility, describe, visual_features


OUT = RESULTS / "heldout_vision.json"
LOCK_OUT = RESULTS / "heldout_vision_lock.json"
CACHE = RESULTS / "heldout_inputs.pt"
CACHE_RECEIPT = RESULTS / "heldout_inputs.json"
GEOMETRY = RESULTS / "geometry_selection.json"
REFERENCE_RESULTS = PRIOR / "results" / "evaluation.json"
VISUAL_VARIANTS = {
    "predicted_native": ("predicted", "predicted_native"),
    "predicted_matched_diagnostic": ("predicted", "predicted"),
    "reference_matched_diagnostic": ("reference", "reference"),
}


def verify_selected_checkpoints():
    geometry = read(GEOMETRY)
    assert geometry["cohort_sha256"] == digest(LOCK)
    assert geometry["mode"] in MODES
    geometry_records = load_trials("geometry", MODES)
    assert geometry_records == geometry["modes"]
    vision_records = load_trials("vision", VISUAL_MODES)
    by_seed = {}
    for seed in SEEDS:
        geometry_row = next(r for r in geometry["modes"][geometry["mode"]] if r["seed"] == seed)
        vision = {}
        for mode, trials in vision_records.items():
            run = next(r for r in trials if r["seed"] == seed)
            assert run["stage"] == "vision" and run["mode"] == mode
            assert run["cohort_sha256"] == digest(LOCK)
            assert run["geometry_mode"] == geometry["mode"]
            assert run["geometry_weight_sha256"] == geometry_row["selected"]["sha256"]
            assert run["parent_sha256"] == geometry_row["parent_sha256"]
            assert run["visual_cache_sha256"] == digest(HERE / "visible_features.pt")
            assert run["probe_sha256"] == digest(HERE / "geometry_probe.py")
            vision[mode] = {
                **run["selected"],
                "run_sha256": digest(RESULTS / "vision" / mode / f"seed_{seed}" / "run.json"),
            }
        assert geometry_row["cohort_sha256"] == digest(LOCK)
        by_seed[str(seed)] = {
            "parent_sha256": geometry_row["parent_sha256"],
            "geometry": geometry_row["selected"],
            "vision": vision,
        }
    lock = dict(cohort_sha256=digest(LOCK), geometry_selection_sha256=digest(GEOMETRY),
                prior_evaluation_sha256=digest(REFERENCE_RESULTS),
                source_sha256=digest(Path(__file__).resolve()), geometry_mode=geometry["mode"],
                seeds=by_seed,
                requested_modes=list(VISUAL_VARIANTS),
                replay_policy="all 128 previously held-out RGB triplets; no weight selection on these scores")
    persist(LOCK_OUT, lock)
    return lock


def wait_for_inputs(timeout_s):
    weights = [RESULTS / "vision" / mode / f"seed_{seed}" / "run.json"
               for mode in VISUAL_MODES for seed in SEEDS]
    required = [GEOMETRY, CACHE, CACHE_RECEIPT, *weights]
    deadline = monotonic() + timeout_s
    announced = None
    while missing := [file.relative_to(HERE).as_posix() for file in required if not file.is_file()]:
        if missing != announced:
            print("waiting for", missing, flush=True)
            announced = missing
        if monotonic() >= deadline:
            raise TimeoutError(f"Unfinished prerequisites: {', '.join(missing)}")
        sleep(4)


def validated_inputs(runtime, lock):
    """Consume the geometry replay's shared cache without reading any fresh RGB."""
    proof = read(CACHE_RECEIPT)
    assert proof["cache_sha256"] == digest(CACHE)
    assert proof["geometry_selection_sha256"] == lock["geometry_selection_sha256"]
    assert proof["source_evaluation_sha256"] == lock["prior_evaluation_sha256"]
    assert proof["cohort_sha256"] == lock["cohort_sha256"]
    assert proof["samples"] == 128 and proof["views_per_sample"] == 3
    previous_run = read(REFERENCE_RESULTS)
    assert proof["source_selection_sha256"] == previous_run["selection_sha256"]
    assert proof["receipt_count"] == len(previous_run["blind_receipt"])
    data = materialize(runtime, torch.load(CACHE, weights_only=True, map_location="cpu"))
    assert len(data.items) == 128 and data.tokens.shape[1] == 3
    assert all(x["row"]["split"] == "blind" for x in data.items)
    assert {x["look"] for x in data.items} == {"plain", "varied"}
    assert matched(data)["conflict"].shape == (24, 2)
    assert matched(data)["far"].shape == (32, 2)
    previous = previous_run["representatives"]["previous_B"]["cases"]
    assert [(x["row"]["id"], x["look"]) for x in data.items] == [(x["id"], x["look"]) for x in previous]
    return data, proof


def load_head(module, choice):
    path = HERE / choice["path"]
    assert digest(path) == choice["sha256"]
    module.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return module.eval().requires_grad_(False)


@torch.no_grad()
def compare(runtime, source, norm, data, visual, lock, seed):
    cell = lock["seeds"][str(seed)]
    model, weight = make_geometry_probe(runtime, source, norm, seed, lock["geometry_mode"])
    assert weight == cell["parent_sha256"]
    load_head(model.head, cell["geometry"])
    model.eval().requires_grad_(False)
    base, embedding = freeze_features(model, data)
    start = model.predict_from_features(base, embedding)

    heads = {mode: load_head(VisualHead(40, model, embedding.shape[1]), cell["vision"][mode])
             for mode in VISUAL_MODES}
    values = {"inherited_geometry": start}
    for variant, (mode, cue) in VISUAL_VARIANTS.items():
        features = torch.cat((embedding, start, visual[cue]), dim=1)
        values[variant] = start.index_add(1, model.previous.indices, heads[mode](features))
        assert torch.isfinite(values[variant]).all()

    results = {mode: evaluate(runtime, norm, data, raw) for mode, raw in values.items()}
    return {mode: {
        "summary": visualize_metrics(report),
        "all": report["all"],
        "paired": report["paired"],
        "changes_vs_inherited": changes(results["inherited_geometry"]["cases"], report["cases"]),
        "cases": report["cases"],
    } for mode, report in results.items()}


def changes(before, after):
    cohorts = ("crossbar_collision", "physical", "joint")
    results = {key: dict(new_pass=0, new_failure=0) for key in cohorts}
    for a, b in zip(before, after, strict=True):
        assert (a["id"], a["look"]) == (b["id"], b["look"])
        previous = (not a["crossbar_collision"], physical(a), joint_ok(a))
        current = (not b["crossbar_collision"], physical(b), joint_ok(b))
        for key, first, second in zip(cohorts, previous, current, strict=True):
            results[key]["new_pass"] += int(not first and second)
            results[key]["new_failure"] += int(first and not second)
    return results


def run(timeout_s):
    wait_for_inputs(timeout_s)
    lock = verify_selected_checkpoints()
    print("heldout vision locked", lock["geometry_mode"], list(lock["seeds"]), flush=True)
    runtime, source, norm, _ = engine()
    data, cache_receipt = validated_inputs(runtime, lock)
    visual = build_visibility(data, list(range(len(data.items))), (0, 1, 2), template=runtime.body.template,
                              faces=runtime.body.faces, weights=runtime.body.weights, reference_root=PRIOR)
    cue = {mode: visual_features(visual, mode) for mode in {v for _, v in VISUAL_VARIANTS.values()}}
    cue["reference_visible"] = visual_features(visual, "reference_visible")
    visibility = describe(visual, cue)
    print("heldout visibility", visibility["visible"], "/", visibility["total_landmark_views"], flush=True)
    cases = {}
    for seed in SEEDS:
        row = compare(runtime, source, norm, data, cue, lock, seed)
        cases[str(seed)] = row
        print("heldout vision", seed, {mode: result["summary"] for mode, result in row.items()}, flush=True)
    persist(OUT, dict(lock_sha256=digest(LOCK_OUT), heldout_inputs_sha256=digest(CACHE),
                      heldout_receipt_sha256=digest(CACHE_RECEIPT), cache_receipt=cache_receipt,
                      geometry_mode=lock["geometry_mode"], observations=visibility, results=cases))
    print("saved", OUT.relative_to(HERE).as_posix(), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--wait-seconds", type=int, default=1200)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.wait_seconds)
