"""Compare one-pass outputs after validation has locked all six weights."""
import torch

from gradient_model import HERE, MODES, PARENT, RESULTS, amplitude, checkpoint, sources, starting_model
from assess_amplitude import measure
from assess_height import check_receipts
from direct_model import digest, model_inputs, read, write
from evidence_data import HEIGHT
from pose_evidence import FURNITURE, conditioned, load_locator


def replay(runtime, locator, root):
    if root != HERE:
        return amplitude.capture(runtime, locator, root, "blind")
    evidence = amplitude.mix.seat.follow.evidence
    evidence.SPLITS[HERE] = {"blind": (32, 3)}
    try:
        return evidence.dataset(runtime, locator, root, "blind")
    finally:
        del evidence.SPLITS[HERE]


def compare_cases(baseline, tested):
    pairs = list(zip(baseline["cases"], tested["cases"], strict=True))
    assert all((a["id"], a["look"]) == (b["id"], b["look"]) for a, b in pairs)

    def physical(case):
        return case["collision_free"] and case["seat_supported"]

    gains = [b for a, b in pairs if not physical(a) and physical(b)]
    losses = [b for a, b in pairs if physical(a) and not physical(b)]
    return dict(gains=[(r["id"], r["look"]) for r in gains], losses=[(r["id"], r["look"]) for r in losses],
                lost_floor=sum(r["floor_hit"] > .1 for r in losses),
                lost_seat=sum(not r["seat_supported"] for r in losses),
                lost_furniture=sum(r["furniture_hit"] > .1 or r["intersecting_triangles"] > 0 or bool(r["enclosed"])
                                   for r in losses))


def run():
    lock_path = RESULTS / "selection.json"
    lock = read(lock_path)
    locator_path = amplitude.mix.seat.follow.EVIDENCE / "results/locator_selection.json"
    assert digest(PARENT) == lock["parent_sha256"] and digest(locator_path) == lock["locator_sha256"]
    assert all(digest(HERE / p) == stamp for p, stamp in lock["sealed"].items())
    locator = load_locator(read(locator_path))
    runtime, source, norm = model_inputs()
    starting = sources()
    baseline = "parent_floor"
    cohorts = (("blind", HERE), ("amplitude_replay", amplitude.HERE), ("mixed_replay", amplitude.MIX),
               ("seat_replay", amplitude.mix.SEAT), ("furniture_replay", FURNITURE))
    captures = {name: replay(runtime, locator, root) for name, root in cohorts}
    checked = lock["receipt"] | read(HEIGHT / "results/selection.json")["train_val_receipt"]
    check_receipts(captures["blind"][0], [data for name, (data, _, _) in captures.items() if name != "blind"],
                   {"train_val_receipt": checked})
    models = {baseline: starting_model(source, starting[1]["seed"], starting)}
    models.update({name: checkpoint(source, g["representative"], starting) for name, g in lock["modes"].items()})
    results = {}
    data_sets = {}
    for split, (data, _, seen) in captures.items():
        actual = conditioned(data, seen["trained_locator"])
        data_sets[split] = actual
        results[split] = {}
        for key, model in models.items():
            measured = measure(runtime, model, norm, actual, split == "blind")
            results[split][key] = measured
            s = measured["all"]
            print(split, key, "joint", s["all_requirements"], "physical", s["pose"]["physical"],
                  "lift side", s["lift_correct"], "height mm", round(s["raised_height_mae_mm"], 2), flush=True)
    old = read(amplitude.RESULTS / "evaluation.json")["results"]
    for split, saved in (("amplitude_replay", "blind"), ("mixed_replay", "mixed_replay"),
                         ("seat_replay", "seat_replay"), ("furniture_replay", "furniture_replay")):
        actual = results[split][baseline]["cases"]
        expected = old[saved]["old_floor"]["cases"]
        for a, b in zip(actual, expected, strict=True):
            assert all(a[p] == b[p] for p in ("id", "look", "planted", "complete", "collision_free", "seat_supported"))
    blind = results["blind"]
    all_seeds = {}
    for seed in starting[0]:
        selected = {baseline: starting[0][seed]}
        selected.update({k: next(r for r in g["trials"] if r["seed"] == seed) for k, g in lock["modes"].items()})
        estimates = {}
        for key, entry in selected.items():
            representative = starting[1] if key == baseline else lock["modes"][key]["representative"]
            if seed == representative["seed"]:
                estimates[key] = blind[key]
            else:
                model = starting_model(source, seed, starting) if key == baseline else checkpoint(source, entry, starting)
                estimates[key] = measure(runtime, model, norm, data_sets["blind"], False)
        both = compare_cases(estimates["full_gradient"], estimates["lifted_leg_only"])
        all_seeds[str(seed)] = dict(scores={k: {f: m[f] for f in ("all", "kind")} for k,m in estimates.items()},
                                    physical_flips=both)
        print("paired seed", seed, [(k, v["all"]["all_requirements"], v["all"]["pose"]["physical"])
                    for k, v in estimates.items()], flush=True)
    gates = {}
    for key in MODES:
        s = blind[key]["all"]
        total = s["pose"]["total"]
        replay_ok = all(table[key]["all"]["all_requirements"] >= table[baseline]["all"]["all_requirements"]
                        for split, table in results.items() if split != "blind")
        gates[key] = dict(physical=s["pose"]["physical"] == total, joint=s["all_requirements"] >= .9*total,
                          replay=replay_ok)
    passed = [key for key, gate in gates.items() if all(gate.values())]
    write(RESULTS / "evaluation.json", dict(results=results, seeds=all_seeds, gates=gates,
          physical_flips=compare_cases(blind["full_gradient"], blind["lifted_leg_only"]),
          selected=max(passed, key=lambda key: blind[key]["all"]["all_requirements"], default=None),
          selection_sha256=digest(lock_path), blind_receipt=captures["blind"][0].receipt))
    print("qualification", gates, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()

