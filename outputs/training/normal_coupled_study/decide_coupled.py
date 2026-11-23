"""Apply the locked training and photo-replay criteria to the two new arms."""
from run_coupled import ANCHOR, MODES, PROTOCOL, RESULTS, prior


def delta(old, new, measures):
    return {key: new[key]["mean"] - old[key]["mean"] for key in measures}


def grade(control, candidate, reference, setup):
    a, b = (x["normal"]["fixed_val"] for x in (control, candidate))
    a_results, b_results = (x["val"] for x in (reference, setup))
    a_response, b_response = (x["response"] for x in (reference, setup))
    projection = delta(a["projection"], b["projection"], ("shoulder", "wrist", "knee"))
    checks = dict(
        support=b["support_pass"] > a["support_pass"],
        joint=b_results["joint"] > a_results["joint"],
        physical=b_results["physical"] >= a_results["physical"],
        coarse=b_results["action"] >= a_results["action"],
        seat=b["seat"] <= a["seat"],
        near=b_results["pair_joint"] >= a_results["pair_joint"],
        deep_floor=b_results["floor_gt_5"] <= a_results["floor_gt_5"],
        swap=all(candidate["swap"]["by_direction"][kind]["support_pass"] >= count["support_pass"]
                 for kind, count in control["swap"]["by_direction"].items()),
        response=(b_response["passes"] >= a_response["passes"] and
                  b_response["passes_with_fixed"] >= a_response["passes_with_fixed"]),
        projection=all(v <= .25 for v in projection.values()),
    )
    return checks, projection


def readout():
    read, digest = prior.read, prior.digest
    selection_path, review_path = RESULTS / "selection.json", RESULTS / "evaluation.json"
    selection, review = read(selection_path), read(review_path)
    assert selection["protocol_sha256"] == review["protocol_sha256"] == digest(PROTOCOL)
    assert review["selection_sha256"] == digest(selection_path)
    old_c = read(ANCHOR / "results/selection.json")["modes"]["control"]
    old_a = read(prior.RESULTS / "selection.json")["modes"]["A"]
    outcomes = {}
    for tag in ("selected", "final"):
        result = {}
        for mode in MODES:
            measures = (("bilateral_pad_delta_abs_mm", "pelvis_to_support_pad_abs_mm") if mode == "relative"
                        else ("root_tilt_deg", "scene_xy_mm"))
            mechanism_control = "control" if mode == "relative" else "relative"
            rows, standard_a, candidate_v = [], [], []
            for i, seed in enumerate(prior.SEEDS):
                all_runs = review["modes"]
                control, candidate = (all_runs[name][str(seed)][tag] for name in ("control", mode))
                target = (control if mechanism_control == "control" else all_runs[mechanism_control][str(seed)][tag])
                a, c, x = [r["selected"] if tag == "selected" else r["history"][-1] for r in
                           (old_a[i], old_c[i], selection["modes"][mode][i])]
                differences = delta(target["normal"]["fixed_val"]["diagnostics"],
                                    candidate["normal"]["fixed_val"]["diagnostics"], measures)
                checks, projection = grade(control, candidate, c, x)
                rows.append(dict(seed=seed, mechanism_delta=differences,
                                 mechanism_pass=all(v < 0 for v in differences.values()),
                                 checks=checks, projection_delta_px=projection,
                                 photo_ready=all(checks.values()) and prior.permitted(a, x)))
                standard_a.append(a["val"])
                candidate_v.append(x["val"])
            result[mode] = dict(seeds=rows,
                                mechanism_supported=sum(row["mechanism_pass"] for row in rows) >= 2,
                                evaluate_photos=sum(row["photo_ready"] for row in rows) >= 2,
                                expansion=prior.expansion_result(standard_a, candidate_v))
        outcomes[tag] = result
        print(tag, result, flush=True)
    prior.persist(RESULTS / "decision.json",
                  dict(protocol_sha256=digest(PROTOCOL), selection_sha256=digest(selection_path),
                       evaluation_sha256=digest(review_path), checkpoints=outcomes))


if __name__ == "__main__":
    readout()
