"""Evaluate each locked checkpoint using only its first prediction per RGB triplet."""
from pathlib import Path
from statistics import mean

import torch

from bench_data import HERE, ORIGINAL, PREVIOUS, SIDES, bench_capture, partitions, reference, verify_disjoint
import direct_data
from direct_model import DirectPose, digest, loaded, model_inputs, read, write
from assess_direct import paired_interval, report
from train_bench import MODES, RESULTS
import train_direct as core


def replay(runtime):
    direct_data.HERE = PREVIOUS
    try:
        data = direct_data.capture(runtime, "blind")
    finally:
        direct_data.HERE = ORIGINAL
    by_id = {entry["row"]["id"]: entry["row"] for entry in data.items}
    data.neutral = {row["family"]: direct_data.labels(PREVIOUS, row)[2]
                    for row in by_id.values() if row["action"] == "base"}
    data.support = {case: tuple(side for side in SIDES if side != row["lifted_side"])
                    for case, row in by_id.items()}
    return data


def check_seal(blind, replayed, selection):
    prior = ORIGINAL / "results/selection.json"
    assert digest(prior) == selection["source_selection_sha256"]
    assert all(digest(HERE / name) == stamp for name, stamp in selection["sealed"].items())
    verify_disjoint(blind, replayed)
    locked = [set(), set(), set(), set()]
    for file, stamp in selection["train_val_receipt"].items():
        path = Path(file)
        assert digest(path) == stamp, path
        if path.name == "pose.npz":
            locked[1].add(stamp)
        elif path.name == "furniture.json":
            locked[2].add(str(read(path)["collision_boxes"]))
        elif path.name == "cameras.json":
            locked[3].update(str((c["K"], c["R"], c["t"])) for c in read(path))
        elif path.name in ("train.json", "val.json") and path.parent.name == "references":
            locked[0].update(row["family"] for row in read(path)["examples"])
    assert all(not (a & b) for a, b in zip(partitions(blind), locked, strict=True))


def checkpoint(source, record):
    path = HERE / record["path"]
    assert digest(path) == record["sha256"]
    model = DirectPose(source, True)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def support_summary(rows):
    return dict(total=len(rows), planted=sum(row["planted"] for row in rows),
                floor_hit=sum(row["floor_hit"] > .1 for row in rows),
                floor_hit_gt2=sum(row["floor_hit"] > 2. for row in rows),
                average_floor_depth_mm=mean(row["floor_hit"] for row in rows),
                joint_pass=sum(row["complete"] for row in rows))


def evaluate(runtime, model, norms, data):
    rows = [core.evaluate(runtime, model, norms, data, data.neutral, indices=[i])[0]
            for i in range(len(data.items))]
    for row in rows:
        feet = dict(zip(SIDES, row["metrics"]["feet_mm"], strict=True))
        row["planted_sides"] = data.support[row["id"]]
        row["planted"] = all(-.1 <= feet[side] <= 5. for side in row["planted_sides"])
    assets = sorted({row["asset"] for row in rows})
    return dict(cases=rows, report=report(rows), support=support_summary(rows),
                furniture={asset:support_summary([row for row in rows if row["asset"] == asset])
                           for asset in assets})


def assess():
    chosen = RESULTS / "selection.json"
    decision = read(chosen)
    runtime, source, norms = model_inputs()
    blind = bench_capture(runtime, "blind")
    older = replay(runtime)
    check_seal(blind, older, decision)
    initial = read(ORIGINAL / "results/selection.json")["results"]["C"]["representative"]
    net = loaded(source, initial, "C")
    fresh = {"C": evaluate(runtime, net, norms, blind)}
    regression = {"C": evaluate(runtime, net, norms, older)}
    prior = read(PREVIOUS / "results/evaluation.json")["blind"]["C"]["cases"]
    for a, b in zip(prior, regression["C"]["cases"], strict=True):
        assert (a["id"], a["look"], a["complete"], a["collision_free"], a["seat_supported"]) == (
                b["id"], b["look"], b["complete"], b["collision_free"], b["seat_supported"])
    seed_scores = {}
    for mode in MODES:
        selection = decision["modes"][mode]
        scores = []
        for trial in selection["trials"]:
            model = checkpoint(source, trial)
            result = evaluate(runtime, model, norms, blind)
            scores.append(dict(seed=trial["seed"], selected_step=trial["step"], metrics=result["report"]["all"],
                               support=result["support"]))
            if trial["seed"] == selection["representative"]["seed"]:
                fresh[mode] = result
                regression[mode] = evaluate(runtime, model, norms, older)
            print(mode, trial["seed"], scores[-1], flush=True)
        seed_scores[mode] = scores
    paired, gates = {}, {}
    for mode in MODES:
        base = fresh["C"]["cases"]
        current = fresh[mode]["cases"]
        paired[mode] = {key:paired_interval(base, current, key) for key in ("action", "contact", "both")}
        metrics = fresh[mode]["report"]["all"]
        gates[mode] = dict(rough_with_contact=metrics["match_contact"] >= .90 * metrics["total"],
                           all_physical=metrics["physical"] == metrics["total"],
                           gain=metrics["match_contact"] > fresh["C"]["report"]["all"]["match_contact"])
    paired["bench_vs_original_data"] = {
        key:paired_interval(fresh["original_data"]["cases"], fresh["bench_data"]["cases"], key)
        for key in ("action", "contact", "both")}
    passing = [mode for mode in MODES if all(gates[mode].values())]
    selected = max(passing, key=lambda mode:fresh[mode]["report"]["all"]["match_contact"], default=None)
    write(RESULTS / "evaluation.json", dict(blind=fresh, regression=regression, seed_scores=seed_scores,
          paired=paired, gates=gates, selected=selected, weights_sha256=digest(chosen), blind_receipt=blind.receipt))
    print("qualification", gates, selected, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    assess()
