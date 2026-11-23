"""Audit the sealed fixed- and rotating-triplet heads on identical registered cases."""

from pathlib import Path
from statistics import mean
import sys

import torch


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.with_name("bilateral_fit_study")
RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
SELECTION = RESULTS / "selection.json"

sys.path.insert(0, str(PREVIOUS))
import run_fit
from camera_cross import archived_case, cameras_in_chair_frame


MODES = ("start", "fixed", "multi")
CELLS = {"original": "fixed_train", "wide": "held_wide", "narrow": "held_narrow", "validation": "fixed_val"}
STRATA = ("both", "single")
BINARY = {"support": "planted", "strict": "strict"}
COUNTS = ("total", "support", "physical", "strict", "action", "seat", "bar", "floor", "deep_floor")
JOINTS = 22


def scene_joint_distances_mm(predicted, reference):
    """Return per-pose mean distance in the registered metric frame without alignment."""
    if predicted.ndim != 3 or predicted.shape[1:] != (JOINTS, 3) or predicted.shape != reference.shape:
        raise ValueError("Both pose arrays must align as [poses, 22 body joints, XYZ].")
    return 1000. * (predicted - reference).norm(dim=-1).mean(dim=-1)


def verify_record(path, record, expected_protocol):
    saved = run_fit.prior.read(path)
    assert saved == record
    assert saved["protocol_sha256"] == expected_protocol
    assert saved["history"][-1]["step"] == run_fit.STEPS
    assert run_fit.prior.digest(path.with_name("final.pt")) == saved["weight_sha256"]


def verify_emitted(values, archive, dataset):
    rows = archive["cases"]
    assert [r["id"] for r in rows] == [entry["row"]["id"] for entry in dataset.items]
    recorded = values.new_tensor([r["raw_69"] for r in rows])
    torch.testing.assert_close(values, recorded, rtol=0., atol=0.)


def check_cell(dataset, recorded, original_joints=None):
    rows = recorded["cases"]
    expected = [entry["row"]["id"] for entry in dataset.items]
    assert [row["id"] for row in rows] == expected
    predicted = dataset.joints.new_tensor([row["joints"][:JOINTS] for row in rows])
    reference_error = scene_joint_distances_mm(predicted, dataset.joints[:, :JOINTS])
    displacement = None if original_joints is None else scene_joint_distances_mm(predicted, original_joints)
    assert torch.isfinite(predicted).all() and torch.isfinite(reference_error).all()
    cases = []
    for i, row in enumerate(rows):
        case = archived_case(row)
        case["body_joint_error_mm"] = float(reference_error[i])
        case["body_joint_displacement_mm"] = None if displacement is None else float(displacement[i])
        cases.append(case)
    result = {"cases": cases}
    for label in STRATA:
        summary = dict(recorded[label])
        ids = set(summary["names"])
        selected = [case for case in cases if case["id"] in ids]
        assert [case["id"] for case in selected] == summary["names"]
        assert len(selected) == summary["total"]
        assert summary["support"] == sum(case["planted"] for case in selected)
        assert summary["strict"] == sum(case["strict"] for case in selected)
        summary["body_joint_error_mm"] = mean(case["body_joint_error_mm"] for case in selected)
        summary["body_joint_displacement_mm"] = (
            None if displacement is None else mean(case["body_joint_displacement_mm"] for case in selected)
        )
        result[label] = summary
    return result, predicted


def held_scores(runtime, norm, model, dataset, prediction):
    report = run_fit.prior.evaluate(runtime, norm, dataset, prediction)
    normal = run_fit.normal_checks(runtime, norm, model, dataset, report)
    return dict(both=run_fit.strata(report, normal, dataset, 2),
                single=run_fit.strata(report, normal, dataset, 1), cases=report["cases"])


@torch.no_grad()
def evaluate_head(runtime, norm, model, data, archive):
    cells = {}
    original_joints = None
    for cell, name in CELLS.items():
        dataset = data[name]
        raw = model.emit(name)
        assert raw.shape == (len(dataset.items), 69) and torch.isfinite(raw).all()
        if cell in ("original", "validation"):
            recorded = archive[name]
            verify_emitted(raw, recorded, dataset)
        else:
            recorded = held_scores(runtime, norm, model, dataset, raw)
        matched = original_joints if cell in ("wide", "narrow") else None
        scores, joints = check_cell(dataset, recorded, matched)
        scores["archived_prediction_verified"] = cell in ("original", "validation")
        if cell == "original":
            original_joints = joints
        cells[cell] = scores
    return cells


def aggregate(modes):
    groups = {}
    for mode, seeds in modes.items():
        cells = {}
        for cell in CELLS:
            cells[cell] = {}
            for label in STRATA:
                scores = [run["cells"][cell][label] for run in seeds.values()]
                summary = {key: sum(row[key] for row in scores) for key in COUNTS}
                for key in ("body_joint_error_mm", "body_joint_displacement_mm"):
                    available = [row[key] for row in scores if row[key] is not None]
                    summary[key] = mean(available) if available else None
                cells[cell][label] = summary
        groups[mode] = cells
    return groups


def matched_deltas(modes):
    comparison = {}
    for seed, fixed in modes["fixed"].items():
        multi = modes["multi"][seed]
        cells = {}
        for cell in CELLS:
            a, b = fixed["cells"][cell], multi["cells"][cell]
            band = {}
            for label in STRATA:
                assert a[label]["names"] == b[label]["names"]
                names = set(a[label]["names"])
                before = [row for row in a["cases"] if row["id"] in names]
                after = [row for row in b["cases"] if row["id"] in names]
                changes = {key: b[label][key] - a[label][key] for key in COUNTS if key != "total"}
                for metric, key in BINARY.items():
                    changes[f"{metric}_rescued"] = sum(not x[key] and y[key] for x, y in zip(before, after, strict=True))
                    changes[f"{metric}_regressed"] = sum(x[key] and not y[key] for x, y in zip(before, after, strict=True))
                band[label] = changes
            cells[cell] = band
        comparison[seed] = cells
    return comparison


@torch.no_grad()
def run_replay(seed_only=None):
    from triplet_views import NARROW, ORIGINAL, WIDE, prepare_views

    prior = run_fit.prior
    old_protocol = prior.read(run_fit.PROTOCOL)
    assert old_protocol["hashes"] == run_fit.hashes()
    old_protocol_hash = prior.digest(run_fit.PROTOCOL)
    old_selection_path = run_fit.RESULTS / "selection.json"
    old_selection = prior.read(old_selection_path)
    assert old_selection["protocol_sha256"] == old_protocol_hash
    fixed_records = {r["seed"]: r for r in old_selection["modes"]["contact"]}
    camera_cross = prior.read(run_fit.RESULTS / "camera_cross.json")
    camera_wide = prior.read(run_fit.RESULTS / "camera_wide.json")
    assert camera_wide["camera_cross_sha256"] == prior.digest(run_fit.RESULTS / "camera_cross.json")
    assert camera_cross["protocol_sha256"] == camera_wide["protocol_sha256"] == old_protocol_hash

    if seed_only is None:
        protocol_hash = prior.digest(PROTOCOL)
        selection = prior.read(SELECTION)
        assert selection["protocol_sha256"] == protocol_hash
        multi_records = {r["seed"]: r for r in selection["modes"]["multi"]}
        assert sorted(multi_records) == sorted(fixed_records) == list(prior.SEEDS)
        seeds = prior.SEEDS
        names = MODES
    else:
        seeds = (seed_only,)
        names = ("start", "fixed")

    _, source_records = run_fit.source()
    runtime, weights, norm, data, _ = run_fit.setup()
    _, held = prepare_views(runtime, data)
    data["held_wide"], data["held_narrow"] = held[WIDE], held[NARROW]
    slots = dict(original=ORIGINAL, wide=WIDE, narrow=NARROW, validation=NARROW)
    specs = {}
    for cell, name in CELLS.items():
        dataset = data[name]
        members = [entry["row"]["id"] for entry in dataset.items]
        original = "fixed_val" if cell == "validation" else "fixed_train"
        assert members == old_protocol["rows"][original]
        _, span = cameras_in_chair_frame(dataset)
        specs[cell] = dict(camera_slots=slots[cell], members=members, camera_span=span,
                           new_poses_furniture=(cell == "validation"),
                           held_combination_of_training_camera_pool=(cell in ("wide", "narrow")))

    modes = {name: {} for name in names}
    for seed in seeds:
        model = run_fit.start(runtime, weights, norm, data, seed, source_records[seed])
        model.head.eval()
        fixed_path = run_fit.RESULTS / "contact" / f"seed_{seed}" / "run.json"
        fixed = fixed_records[seed]
        verify_record(fixed_path, fixed, old_protocol_hash)
        assert fixed["source_sha256"] == source_records[seed]["final_sha256"]
        assert fixed["initial_sha256"] == prior.digest_state(model.head)
        files = {
            "start": (run_fit.OLD / "coupled" / f"seed_{seed}" / "final.pt", fixed_path.with_name("step_000.json")),
            "fixed": (fixed_path.with_name("final.pt"), fixed_path.with_name(f"step_{run_fit.STEPS:03}.json")),
        }
        if seed_only is None:
            multi_path = RESULTS / "multi" / f"seed_{seed}" / "run.json"
            multi = multi_records[seed]
            verify_record(multi_path, multi, protocol_hash)
            assert all(multi[key] == fixed[key] for key in ("source_sha256", "initial_sha256", "schedule_sha256"))
            files["multi"] = (multi_path.with_name("final.pt"), multi_path.with_name(f"step_{run_fit.STEPS:03}.json"))

        for mode, (checkpoint, scores) in files.items():
            if mode != "start":
                model.head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            cells = evaluate_head(runtime, norm, model, data, prior.read(scores))
            weight_hash = prior.digest(checkpoint)
            if mode in ("start", "fixed"):
                old = "contact" if mode == "fixed" else mode
                for cell, summary in (
                    ("wide", camera_wide["modes"][old][str(seed)]["alternate"]),
                    ("narrow", camera_cross["modes"][old][str(seed)]["cells"]["train_poses_val_slots"]["summary"]),
                ):
                    assert all(cells[cell]["both"][key] == summary[key] for key in ("support", "strict", "physical"))
                assert weight_hash == camera_wide["modes"][old][str(seed)]["weight_sha256"]
            modes[mode][str(seed)] = dict(weight_sha256=weight_hash, normal_record_sha256=prior.digest(scores), cells=cells)
            print(mode, seed, {cell: (val["both"]["support"], val["both"]["strict"],
                                      val["both"]["body_joint_displacement_mm"])
                               for cell, val in cells.items()}, flush=True)

    if seed_only is None:
        prior.persist(RESULTS / "evaluation.json", dict(
            method="Locked direct meshes. Scene joint distances are unaligned Euclidean means over 22 body joints. "
                   "Held displacement matches the same pose to its original-triplet output, not to ground truth. "
                   "Fixed-train camera slots identify the six existing cameras, not unseen physical cameras.",
            protocol_sha256=protocol_hash, selection_sha256=prior.digest(SELECTION),
            fixed_selection_sha256=prior.digest(old_selection_path), source_sha256=prior.digest(Path(__file__)),
            cells=specs, modes=modes, aggregate=aggregate(modes), fixed_to_multi_deltas=matched_deltas(modes),
        ))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-seed", type=int, choices=run_fit.prior.SEEDS, help="Replay start and fixed without writing results.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run_replay(args.smoke_seed)
