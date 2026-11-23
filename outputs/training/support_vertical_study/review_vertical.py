"""Replay locked support-height checkpoints and separate the two swap directions."""
from pathlib import Path
from statistics import mean
import sys

import torch

HERE = Path(__file__).resolve().parent
HEIGHT = HERE.with_name("support_height_study")
ANCHOR = HERE.with_name("support_anchor_study")
RESULTS = HERE / "results"
PRIOR = ANCHOR / "results"
sys.path[:0] = [str(HEIGHT), str(ANCHOR)]

import training as height
from check_output import _auditable_pads, _mesh_summary, normal_checks, swap_checks
from direct_model import digest, read
from run_diagnostics import persist


SPLITS = ("fixed_train", "fixed_val", "role_val")
DIRECTIONS = ("base_to_lift", "lift_to_base")


def summarize_directions(rows):
    result = {}
    for direction in DIRECTIONS:
        group = [row for row in rows if row["direction"] == direction]
        cues = [row["response"] for row in group if "response" in row]
        result[direction] = dict(
            **_mesh_summary(group),
            fixed_foot_supported=sum(row["fixed_foot_supported"] for row in group),
            fixed_foot_penetrated=sum(row["fixed_foot_height_mm"] < -.1 for row in group),
            fixed_foot_high=sum(row["fixed_foot_height_mm"] > 5. for row in group),
            fixed_pad_mm=_auditable_pads(group, lambda row, pad: pad["pad"].startswith(row["fixed_side"] + "_")),
            fixed_pad_xy_motion_mm=mean(row["fixed_pad_xy_motion_mm"] for row in group),
            fixed_pad_z_motion_mm=mean(row["fixed_pad_z_motion_mm"] for row in group),
            pelvis_z_change_abs_mm=mean(abs(row["pelvis_z_change_mm"]) for row in group),
            target_direction_pass=sum(cue["eligible"] and cue["passes"] for cue in cues) if cues else None,
            stable_responsive_count=sum(row.get("stable_response", False) for row in group) if cues else None,
        )
    return result


@torch.no_grad()
def add_direction_metrics(model, data, pairs, normal_raw, normal_rows, swap):
    role = "role_val"
    a, b = pairs[role].unbind(1)
    assert len(swap["cases"]) == 2 * len(a)
    pads_native = model.skin(normal_raw)
    for direction, (src, dst) in enumerate(((a, b), (b, a))):
        outputs = model.emit(role, src, dst)
        rows = swap["cases"][direction * len(a):(direction + 1) * len(a)]
        stored = outputs.new_tensor([row["raw_69"] for row in rows])
        torch.testing.assert_close(outputs, stored, atol=0., rtol=0.)
        pad_motion = (model.skin(outputs) - pads_native[src]) * 1000.
        for i, (row, source, target) in enumerate(zip(rows, src.tolist(), dst.tolist(), strict=True)):
            assert row["direction"] == DIRECTIONS[direction]
            assert row["source_id"] == data[role].items[source]["row"]["id"]
            assert row["id"] == data[role].items[target]["row"]["id"]
            assert (row["fixed_side"] in ("left", "right")) and normal_rows[source]["id"] == row["source_id"]
            start = 0 if row["fixed_side"] == "left" else 2
            moved = pad_motion[i, start:start + 2]
            row["fixed_pad_xy_motion_mm"] = float(moved[:, :2].norm(dim=1).mean())
            row["fixed_pad_z_motion_mm"] = float(moved[:, 2].abs().mean())
            row["pelvis_z_change_mm"] = 1000. * (row["joints"][0][2] - normal_rows[source]["joints"][0][2])
            if direction == 0:
                torch.testing.assert_close(float(moved.norm(dim=1).mean()), row["response"]["fixed_pad_drift_mm"],
                                           atol=1e-4, rtol=1e-6)
    swap["by_direction"] = summarize_directions(swap["cases"])
    assert swap["support_pass"] == sum(group["support_pass"] for group in swap["by_direction"].values())


def run_receipt(folder, group, seed, selection, model):
    receipt_path = folder / "run.json"
    receipt = read(receipt_path)
    selected = [record for record in selection["modes"][group] if record["seed"] == seed]
    assert len(selected) == 1 and selected[0] == receipt
    assert receipt["mode"] == group and receipt["protocol_sha256"] == selection["protocol_sha256"]
    assert receipt["parent_sha256"] == model.parent_sha
    assert [entry["step"] for entry in receipt["history"]] == [120, 240, 360]
    best = min(receipt["history"], key=lambda entry: entry["rank"])
    assert all(receipt["selected"][k] == value for k, value in best.items())
    return receipt, digest(receipt_path)


@torch.no_grad()
def audit(*, prior_only=False):
    prior_paths = {name: PRIOR / f"{name}.json" for name in ("protocol", "selection", "evaluation", "decision")}
    old_selection = read(prior_paths["selection"])
    old_evaluation = read(prior_paths["evaluation"])
    old_decision = read(prior_paths["decision"])
    assert old_selection["protocol_sha256"] == old_evaluation["protocol_sha256"] == digest(prior_paths["protocol"])
    assert old_decision["selection_sha256"] == digest(prior_paths["selection"])
    assert old_decision["evaluation_sha256"] == digest(prior_paths["evaluation"])
    groups = ("control", "anchor") if prior_only else ("control", "anchor", "vertical")
    if not prior_only:
        new_selection = read(RESULTS / "selection.json")
        assert new_selection["protocol_sha256"] == digest(RESULTS / "protocol.json")
    runtime, source, norm, _ = height.engine()
    data, pairs = height.prepare(runtime)
    modes = {group: {} for group in groups}
    for seed in height.SEEDS:
        model = height.Pilot(runtime, source, norm, data, seed, "C")
        for group in groups:
            known = group != "vertical"
            selected = old_selection if known else new_selection
            group_path = PRIOR if known else RESULTS
            folder = group_path / group / f"seed_{seed}"
            receipt, receipt_sha = run_receipt(folder, group, seed, selected, model)
            baseline = old_selection["modes"]["control"][height.SEEDS.index(seed)]
            assert all(receipt[k] == baseline[k] for k in ("initial_sha256", "schedule_sha256"))
            prior = old_evaluation["modes"][group][str(seed)] if known else None
            assert prior is None or prior["run_sha256"] == receipt_sha
            recorded = {"run_sha256": receipt_sha}
            for tag, entry, checkpoint_sha in (
                ("selected", receipt["selected"], receipt["selected"]["sha256"]),
                ("final", receipt["history"][-1], receipt["final_sha256"]),
            ):
                weights = folder / f"{tag}.pt"
                assert checkpoint_sha == digest(weights)
                if tag == "selected":
                    assert group_path.parent / receipt["selected"]["path"] == weights
                model.head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
                archive = folder / f"{tag}.json"
                archive_sha = digest(archive)
                report = read(archive)
                raw = {}
                for split in SPLITS:
                    values = model.emit(split)
                    rows = report[split]["cases"]
                    assert values.shape == (len(rows), 69) and torch.isfinite(values).all()
                    torch.testing.assert_close(values, values.new_tensor([row["raw_69"] for row in rows]),
                                               atol=0., rtol=0.)
                    raw[split] = values
                if prior is None:
                    normal = {key: normal_checks(runtime, norm, model, data[key], report[key]) for key in SPLITS}
                    swap = swap_checks(runtime, norm, model, data, pairs, report["response"])
                else:
                    assert prior[tag]["checkpoint_sha256"] == checkpoint_sha
                    assert prior[tag]["recorded_meshes_sha256"] == archive_sha
                    normal, swap = prior[tag]["normal"], prior[tag]["swap"]
                add_direction_metrics(model, data, pairs, raw["role_val"], report["role_val"]["cases"], swap)
                recorded[tag] = dict(step=entry["step"], normal=normal, swap=swap, checkpoint_sha256=checkpoint_sha,
                                     recorded_meshes_sha256=archive_sha)
                print(group, seed, tag, entry["step"], "normal support", normal["fixed_val"]["support_pass"],
                      "normal joint", normal["fixed_val"]["joint"],
                      "swap support by direction",
                      [swap["by_direction"][d]["support_pass"] for d in DIRECTIONS],
                      "stable response", swap["stable_responsive_count"], flush=True)
            modes[group][str(seed)] = recorded
    if not prior_only:
        persist(RESULTS / "evaluation.json", dict(protocol_sha256=new_selection["protocol_sha256"],
                selection_sha256=digest(RESULTS / "selection.json"), prior_sha256={k:digest(v)
                for k,v in prior_paths.items()}, audit_source_sha256=digest(Path(__file__)),
                check_output_sha256=digest(ANCHOR / "check_output.py"), modes=modes))
    return modes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    audit(prior_only=args.prior_only)
