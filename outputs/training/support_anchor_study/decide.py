"""Apply the predeclared contact and photo-cue criteria to both checkpoints."""
from run_anchor import HERE, PRIOR_SELECTION, PROTOCOL, RESULTS, SEEDS, digest, persist, read
from training import permitted
from run_joint import expansion_result


def ready_checks(control, anchor, old_control, old_anchor):
    a, b = control["normal"]["fixed_val"], anchor["normal"]["fixed_val"]
    old_a, old_b = old_control["val"], old_anchor["val"]
    ar, br = old_control["response"], old_anchor["response"]
    view = {key: measure["mean"] - a["projection"][key]["mean"]
            for key, measure in b["projection"].items()}
    checks = dict(swap_support=anchor["swap"]["support_pass"] > control["swap"]["support_pass"],
                  normal_support=b["support_pass"] >= a["support_pass"],
                  joint=old_b["joint"] > old_a["joint"],
                  physical=old_b["physical"] >= old_a["physical"],
                  seat=b["seat"] <= a["seat"], near=old_b["pair_joint"] >= old_a["pair_joint"],
                  action=old_b["action"] >= old_a["action"],
                  deep_floor=old_b["floor_gt_5"] <= old_a["floor_gt_5"],
                  lift=br["passes"] >= ar["passes"] and br["passes_with_fixed"] >= 8,
                  projection=all(d <= .25 for d in view.values()))
    return checks, view


def main():
    selection_path = RESULTS / "selection.json"
    audit_path = RESULTS / "evaluation.json"
    selection, audit = read(selection_path), read(audit_path)
    assert selection["protocol_sha256"] == audit["protocol_sha256"] == digest(PROTOCOL)
    prior_a = read(PRIOR_SELECTION)["modes"]["A"]
    decisions = {}
    for tag in ("selected", "final"):
        tests, baseline, variant = [], [], []
        for i, seed in enumerate(SEEDS):
            ab = [audit["modes"][group][str(seed)] for group in ("control", "anchor")]
            for group, outcome in zip(("control", "anchor"), ab, strict=True):
                folder = RESULTS / group / f"seed_{seed}"
                assert outcome["run_sha256"] == digest(folder / "run.json")
                assert outcome[tag]["checkpoint_sha256"] == digest(folder / f"{tag}.pt")
                assert outcome[tag]["recorded_meshes_sha256"] == digest(folder / f"{tag}.json")
            control, anchor = [row[tag] for row in ab]
            a, c, x = [run["selected"] if tag == "selected" else run["history"][-1]
                       for run in (prior_a[i], selection["modes"]["control"][i], selection["modes"]["anchor"][i])]
            checks, drift = ready_checks(control, anchor, c, x)
            legacy = permitted(a, x)
            tests.append(dict(seed=seed, checks=checks, projection_delta_px=drift,
                              contact_ready=all(checks.values()), prior_photo_ready=legacy,
                              photo_ready=all(checks.values()) and legacy,
                              seat_ablation=checks["swap_support"] and not checks["seat"]))
            baseline.append(a["val"])
            variant.append(x["val"])
        decisions[tag] = dict(seeds=tests, evaluate_photos=sum(x["photo_ready"] for x in tests) >= 2,
                              test_seat=sum(x["seat_ablation"] for x in tests) >= 2,
                              expansion=expansion_result(baseline, variant))
        print(tag, decisions[tag], flush=True)
    persist(RESULTS / "decision.json", dict(selection_sha256=digest(selection_path),
                evaluation_sha256=digest(audit_path), decision_source_sha256=digest(HERE / "decide.py"),
                checkpoints=decisions))


if __name__ == "__main__":
    main()
