"""Check frozen, equal-step, and two contact-loss variants on fresh inputs."""
import torch

from margin_model import HERE, MODES, PARENT, RESULTS, checkpoint, previous, sources, starting_model
from assess_amplitude import measure
from assess_gradient import compare_cases, replay as prior_replay
from assess_height import check_receipts
from direct_model import digest, model_inputs, read, write
from evidence_data import HEIGHT
from pose_evidence import FURNITURE, conditioned, load_locator

BASE = "starting_full"


def replay(runtime, locator, root):
    if root != HERE:
        return prior_replay(runtime, locator, root)
    evidence = previous.amplitude.mix.seat.follow.evidence
    evidence.SPLITS[HERE] = {"blind": (32, 3)}
    try:
        return evidence.dataset(runtime, locator, HERE, "blind")
    finally:
        del evidence.SPLITS[HERE]


def contact_counts(rows, data):
    result = {}
    for name in ("all", "both_planted", "single_planted"):
        cohort = [(row, data.support[row["id"]]) for row in rows
                  if name == "all" or len(data.support[row["id"]]) == (2 if name == "both_planted" else 1)]
        result[name] = dict(total=len(cohort), floor=sum(r["floor_hit"] > .1 for r, _ in cohort),
            floor_gt_2_mm=sum(r["floor_hit"] > 2. for r, _ in cohort),
            unsupported=sum(any(r["metrics"]["feet_mm"][side == "right"] > 5. for side in sides)
                            for r, sides in cohort),
            seat=sum(not r["seat_supported"] for r, _ in cohort),
            furniture=sum(r["furniture_hit"] > .1 or r["intersecting_triangles"] > 0 or bool(r["enclosed"])
                          for r, _ in cohort),
            action=sum(r["metrics"]["good"] for r, _ in cohort),
            physical=sum(r["collision_free"] and r["seat_supported"] for r, _ in cohort))
    return result


def evaluate(runtime, model, norms, data):
    result = measure(runtime, model, norms, data, False)
    result["contact"] = contact_counts(result["cases"], data)
    return result


def brief(row):
    scores = row["all"]
    target = row["contact"]["both_planted"]
    return dict(joint=scores["all_requirements"], physical=scores["pose"]["physical"], action=scores["pose"]["action"],
                both_floor=target["floor"], both_float=target["unsupported"], seat=row["contact"]["all"]["seat"],
                lift=scores["lift_correct"], projection_px=round(scores["pose"]["projection_px"], 3))


def run():
    path = RESULTS / "selection.json"
    locked = read(path)
    amplitude = previous.amplitude
    locator_path = amplitude.mix.seat.follow.EVIDENCE / "results/locator_selection.json"
    assert digest(PARENT) == locked["parent_sha256"] and digest(locator_path) == locked["locator_sha256"]
    assert all(digest(HERE / p) == stamp for p, stamp in locked["sealed"].items())
    locator = load_locator(read(locator_path))
    runtime, source, norms = model_inputs()
    starts = sources()
    representative = {BASE: starts[1]}
    representative.update({key: group["representative"] for key, group in locked["modes"].items()})
    models = {BASE: starting_model(source, starts[1]["seed"], starts)}
    models.update({key: checkpoint(source, representative[key], starts) for key in MODES})
    cohorts = (("blind", HERE), ("gradient_replay", previous.HERE), ("amplitude_replay", amplitude.HERE),
               ("mixed_replay", amplitude.MIX), ("seat_replay", amplitude.mix.SEAT), ("furniture_replay", FURNITURE))
    captures = {name: replay(runtime, locator, root) for name, root in cohorts}
    used = locked["receipt"] | read(HEIGHT / "results/selection.json")["train_val_receipt"]
    check_receipts(captures["blind"][0], [value[0] for name, value in captures.items() if name != "blind"],
                   {"train_val_receipt": used})
    results = {}
    previous_results = read(previous.RESULTS / "evaluation.json")["results"]
    for split, (data, _, observed) in captures.items():
        data = conditioned(data, observed["trained_locator"])
        results[split] = {key: evaluate(runtime, model, norms, data) for key, model in models.items()}
        for key, row in results[split].items():
            print(split, key, brief(row), flush=True)
        if split == "blind":
            independent = data
            continue
        expected = previous_results["blind" if split == "gradient_replay" else split]["full_gradient"]["cases"]
        for a, b in zip(results[split][BASE]["cases"], expected, strict=True):
            assert all(a[p] == b[p] for p in ("id", "look", "planted", "complete", "collision_free", "seat_supported"))

    seeds = {}
    for seed in starts[0]:
        estimates = {BASE: (results["blind"][BASE] if starts[1]["seed"] == seed else
                            evaluate(runtime, starting_model(source, seed, starts), norms, independent))}
        for key in MODES:
            record = next(r for r in locked["modes"][key]["trials"] if r["seed"] == seed)
            estimates[key] = (results["blind"][key] if representative[key]["seed"] == seed else
                              evaluate(runtime, checkpoint(source, record, starts), norms, independent))
        seeds[str(seed)] = dict(
            scores={key: {field: row[field] for field in ("all", "kind", "contact")} for key, row in estimates.items()},
            flips={key: compare_cases(estimates["control"], estimates[key]) for key in MODES[1:]})
        print("paired", seed, {key: brief(row) for key, row in estimates.items()}, flush=True)

    gates = {}
    for key in MODES:
        score = results["blind"][key]["all"]
        total = score["pose"]["total"]
        gates[key] = dict(physical=score["pose"]["physical"] == total,
            joint=score["all_requirements"] >= .9 * total,
            replay=all(rows[key]["all"]["all_requirements"] >= rows[BASE]["all"]["all_requirements"]
                       for split, rows in results.items() if split != "blind"))
    passing = [key for key, gate in gates.items() if all(gate.values())]
    write(RESULTS / "evaluation.json", dict(results=results, seeds=seeds, gates=gates,
          selected=max(passing, key=lambda key: results["blind"][key]["all"]["all_requirements"], default=None),
          selection_sha256=digest(path), blind_receipt=independent.receipt))
    print("qualification", gates, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()
