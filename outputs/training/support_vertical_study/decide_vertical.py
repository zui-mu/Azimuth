"""Evaluate the preregistered vertical-contact and estimate-input gates."""
import sys

from run_vertical import ANCHOR, RESULTS, PROTOCOL, prior

sys.path.insert(0, str(ANCHOR))
from decide import ready_checks


def assess():
    read, digest = prior.read, prior.digest
    selection_file = RESULTS / "selection.json"
    evaluation_file = RESULTS / "evaluation.json"
    selection, audit = read(selection_file), read(evaluation_file)
    assert selection["protocol_sha256"] == audit["protocol_sha256"] == digest(PROTOCOL)
    anchor = read(ANCHOR / "results/selection.json")
    prior_a = read(prior.RESULTS / "selection.json")["modes"]["A"]
    outcomes = {}
    for tag in ("selected", "final"):
        rows, baseline, variants = [], [], []
        for i, seed in enumerate(prior.SEEDS):
            control, candidate = (audit["modes"][group][str(seed)][tag] for group in ("control", "vertical"))
            a,c,x = [row["selected"] if tag == "selected" else row["history"][-1] for row in
                     (prior_a[i], anchor["modes"]["control"][i], selection["modes"]["vertical"][i])]
            checks, drift = ready_checks(control, candidate, c, x)
            relative = x["response"]["passes_with_fixed"] - c["response"]["passes_with_fixed"]
            old_swap, new_swap = control["swap"], candidate["swap"]
            dz = (new_swap["fixed_pad_mm"]["vertical_abs_mm"]["mean"] -
                  old_swap["fixed_pad_mm"]["vertical_abs_mm"]["mean"])
            support_gain = {name: group["support_pass"] - old_swap["by_direction"][name]["support_pass"]
                            for name, group in new_swap["by_direction"].items()}
            hypothesis = (dz < 0. and support_gain["base_to_lift"] > 0
                          and support_gain["lift_to_base"] >= 0 and relative >= 0)
            photo_ready = all(checks.values()) and prior.permitted(a, x)
            rows.append(dict(seed=seed, height_error_delta_mm=dz, support_gain=support_gain,
                             stable_response_delta=relative, projection_delta_px=drift,
                             hypothesis_pass=hypothesis, contact_checks=checks, photo_ready=photo_ready))
            baseline.append(a["val"])
            variants.append(x["val"])
        outcomes[tag] = dict(seeds=rows, hypothesis_supported=sum(x["hypothesis_pass"] for x in rows) >= 2,
                             evaluate_photos=sum(x["photo_ready"] for x in rows) >= 2,
                             expansion=prior.expansion_result(baseline, variants))
        print(tag, outcomes[tag], flush=True)
    prior.persist(RESULTS / "decision.json", dict(selection_sha256=digest(selection_file),
                  evaluation_sha256=digest(evaluation_file), checkpoints=outcomes))


if __name__ == "__main__":
    assess()
