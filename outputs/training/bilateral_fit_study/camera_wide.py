"""Select an alternate camera triplet by geometry and replay the same training poses."""

from itertools import combinations
from pathlib import Path

import torch

from camera_cross import CAMERA_FIELDS, LOCK, cameras_in_chair_frame, outcome, score, select_rows, training_data
from run_fit import HERE, MODES, OLD, PROTOCOL, RESULTS, STEPS, hashes, prior, setup, source, start


def choose_views(archive, train, cohort_indices):
    """Select only on calibrated angles while excluding triples sharing two cameras."""
    from types import SimpleNamespace

    origin = tuple(train["cameras"])
    subset_indices = torch.tensor([train["indices"][i] for i in cohort_indices])
    joints = archive.joints[subset_indices]

    def span(slots):
        sample = SimpleNamespace(tokens=archive.tokens[subset_indices][:, slots], joints=joints, items=subset_indices)
        return cameras_in_chair_frame(sample)[1]

    baseline = span(origin)
    trials = []
    for slots in combinations(range(archive.tokens.shape[1]), 3):
        shared = len(set(slots) & set(origin))
        if shared > 1:
            continue
        angles = span(slots)
        difference = abs(baseline["mean_pair_angle_deg"] - angles["mean_pair_angle_deg"])
        trials.append(dict(slots=slots, shared=shared, angles=angles, mean_abs_delta_deg=difference))
    trials.sort(key=lambda x: (x["mean_abs_delta_deg"], x["slots"]))
    return origin, baseline, trials


@torch.no_grad()
def main():
    protocol = prior.read(PROTOCOL)
    assert protocol["hashes"] == hashes()
    seal = prior.digest(PROTOCOL)
    cross_file = RESULTS / "camera_cross.json"
    cross = prior.read(cross_file)
    cross_hash = prior.digest(cross_file)
    assert cross["protocol_sha256"] == seal
    cohort = prior.read(HERE / "cohort_audit.json")["cohorts"]["fixed_train"]
    _, receipts = source()
    runtime, weights, norm, data, _ = setup()
    archive, _ = training_data(runtime)
    indices = cohort["both_indices"]
    train = prior.read(LOCK)["split"]["train"]
    slots, base_angles, ranked = choose_views(archive, train, indices)
    chosen = ranked[0]
    print("selected before replaying weights", slots, base_angles, chosen, flush=True)
    training = data["fixed_train"]
    alternate = select_rows(archive, dict(train, cameras=chosen["slots"]))
    assert [r["row"] for r in alternate.items] == [r["row"] for r in training.items]
    assert alternate.assets == training.assets and alternate.support == training.support
    assert all(torch.equal(getattr(alternate, key), getattr(training, key)) for key in ("q", "t", "joints", "surfaces"))
    assert not torch.equal(alternate.tokens[..., CAMERA_FIELDS], training.tokens[..., CAMERA_FIELDS])
    assert [alternate.items[i]["row"]["id"] for i in indices] == cohort["both_ids"]
    data["fixed_train_wide"] = alternate
    outputs = {mode: {} for mode in ("start", *MODES)}
    for seed in prior.SEEDS:
        model = start(runtime, weights, norm, data, seed, receipts[seed])
        model.head.eval()
        for mode, runs in outputs.items():
            root = OLD / "coupled" if mode == "start" else RESULTS / mode
            folder = root / f"seed_{seed}"
            checksum = cross["modes"][mode][str(seed)]["weight_sha256"]
            checkpoint = folder / "final.pt"
            assert prior.digest(checkpoint) == checksum
            model.head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            record = folder / ("final.json" if mode == "start" else f"step_{STEPS:03}.json")
            ref = prior.read(record)["fixed_train"]["cases"]
            raw = model.emit("fixed_train")
            assert torch.equal(raw, raw.new_tensor([r["raw_69"] for r in ref]))
            cases = score(runtime, norm, alternate, indices, model.emit("fixed_train_wide")[indices])
            assert [x["id"] for x in cases] == cohort["both_ids"]
            summary = outcome(cases)
            original = cross["modes"][mode][str(seed)]["cells"]["train_poses_train_slots"]["summary"]
            runs[str(seed)] = dict(weight_sha256=checksum, archived_prediction_verified=True,
                                   original=original, alternate=summary, cases=cases)
            print(seed, mode, "support", original["support"], summary["support"],
                  "strict", original["strict"], summary["strict"], flush=True)
    assert prior.digest(cross_file) == cross_hash
    prior.persist(RESULTS / "camera_wide.json", dict(
        rule="Among all training triples sharing at most one slot with the original, minimize the absolute "
             "difference in mean angular separation of camera rays toward the pelvis for the 16 poses. "
             "Ties are lexicographic. Only camera calibration and reference pelvis position are used for selection.",
        source_sha256=prior.digest(Path(__file__)), protocol_sha256=seal, camera_cross_sha256=cross_hash,
        original_slots=slots, original_angles=base_angles, candidates=ranked, chosen=chosen,
        pose_ids=cohort["both_ids"], modes=outputs))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
