"""Compare locked pose outputs while changing only the support or height cue."""
from pathlib import Path

import torch

from prepare_estimated import CACHE, RECEIPT
from training import HERE, PROTOCOL, RESULTS, Pilot, engine, evaluate, manifest, prepare, score_roles, stats
from run_diagnostics import persist
from direct_model import digest, read

SELECTION = RESULTS / "selection.json"
OUTPUT = RESULTS / "estimated_evaluation.json"
VARIANTS = ("reference", "state", "height", "both")


def kwargs_for(variant, estimated, seed):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown cue variant {variant!r}")
    inputs = {}
    if variant in ("state", "both"):
        inputs["support"] = estimated["support_flag"][seed]
    if variant in ("height", "both"):
        inputs["height"] = estimated["height_m"]
        inputs["valid"] = estimated["height_valid"]
    return inputs


def checked_inputs(estimated, receipt, model, datasets, seed):
    for key in ("fixed_val", "role_val"):
        item = estimated[key]
        ids = [row["row"]["id"] for row in datasets[key].items]
        assert item["ids"] == ids
        torch.testing.assert_close(item["reference_height_m"], model.ref_heights[key], atol=2e-5, rtol=1e-6)
        assert item["height_m"].shape == item["height_valid"].shape == (len(ids), 4)
        assert item["support_flag"][seed].shape == (len(ids), 2)
        assert torch.isfinite(item["height_m"]).all()
        assert int(item["height_valid"].sum()) == receipt["rows"][key]["native"]["valid"]


def score(runtime, norm, model, data, pairs, native, seed, variant):
    emitted = {name: model.emit(name, **kwargs_for(variant, native[name], seed))
               for name in ("fixed_val", "role_val")}
    assert all(torch.isfinite(raw).all() for raw in emitted.values())
    fixed = evaluate(runtime, norm, data["fixed_val"], emitted["fixed_val"])
    role = score_roles(runtime, norm, data["role_val"], emitted["role_val"], None, pairs["role_val"], "A")
    return dict(val=stats(fixed), role=role["summary"], cases=dict(fixed_val=fixed["cases"], role_val=role["cases"]))


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    selected = read(SELECTION)
    assert selected["phase2"], "Stage 1 did not authorize the Stage 2 evaluation"
    assert selected["protocol_sha256"] == digest(PROTOCOL)
    protocol = read(PROTOCOL)
    assert protocol["hashes"] == manifest()
    receipt = read(RECEIPT)
    assert receipt["estimated_sha256"] == digest(CACHE)
    assert not OUTPUT.exists(), "The frozen cue comparison is already available"
    native = torch.load(CACHE, weights_only=True, map_location="cpu")
    runtime, source, norm, _ = engine()
    data, pairs = prepare(runtime)
    results = {}
    for mode in selected["phase2"]:
        assert mode in ("B", "C")
        assert sum(selected["ready"]["selected"][mode]) >= 2
        results[mode] = {}
        trials = selected["modes"][mode]
        for trial_index, trial in enumerate(trials):
            seed = str(trial["seed"])
            setup = Pilot(runtime, source, norm, data, trial["seed"], mode)
            assert setup.parent_sha == trial["parent_sha256"]
            checkpoint = HERE / trial["selected"]["path"]
            assert trial["selected"]["sha256"] == digest(checkpoint)
            setup.head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            setup.head.eval()
            checked_inputs(native, receipt, setup, data, seed)
            measures = {variant: score(runtime, norm, setup, data, pairs, native, seed, variant)
                        for variant in VARIANTS}
            assert measures["reference"]["val"] == trial["selected"]["val"]
            assert measures["reference"]["role"] == trial["selected"]["role"]
            baseline = measures["reference"]["val"]
            shifts = {name: {indicator: row["val"][indicator] - baseline[indicator]
                             for indicator in ("pair_joint", "pair_physical", "joint", "physical", "action", "bar",
                                               "floor_gt_5")}
                      for name, row in measures.items() if name != "reference"}
            results[mode][seed] = dict(checkpoint=trial["selected"]["path"], sha256=trial["selected"]["sha256"],
                                       stage1_pass=selected["ready"]["selected"][mode][trial_index], outputs=measures,
                                       difference=shifts)
            print(mode, seed, "near-pair pass", {v: row["val"]["pair_joint"] for v, row in measures.items()},
                  "overall pass", {v: row["val"]["joint"] for v, row in measures.items()}, flush=True)
    persist(OUTPUT, dict(selection_sha256=digest(SELECTION), protocol_sha256=digest(PROTOCOL),
                        estimated_inputs_sha256=digest(CACHE), evaluation_source_sha256=digest(Path(__file__)),
                        results=results))


if __name__ == "__main__":
    main()
