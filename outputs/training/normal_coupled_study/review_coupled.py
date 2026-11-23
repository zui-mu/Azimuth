"""Replay locked predictions and measure pose and contact errors in chair coordinates."""
import argparse
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
HEIGHT = HERE.with_name("support_height_study")
ANCHOR = HERE.with_name("support_anchor_study")
VERTICAL = HERE.with_name("support_vertical_study")
RESULTS = HERE / "results"
PRIOR = ANCHOR / "results"
GROUPS = ("control", "relative", "coupled")
SPLITS = ("fixed_train", "fixed_val", "role_val")
sys.path[:0] = [str(HEIGHT), str(ANCHOR), str(VERTICAL)]

import training as height
from azimuth.body import axis_angle_to_matrix
from bar_metrics import joint_ok, physical
from check_output import normal_checks, swap_checks
from direct_model import digest, read
from review_vertical import add_direction_metrics, run_receipt
from run_diagnostics import persist


def _angle_deg(vectors, reference):
    sine = torch.linalg.cross(vectors, reference, dim=-1).norm(dim=-1)
    cosine = (vectors * reference).sum(dim=-1)
    return torch.rad2deg(torch.atan2(sine, cosine))


def relative_errors(pad_z_error_mm, pelvis_z_error_mm, support):
    """Measure signed-gap residuals using only labeled feet and exact anchor heights."""
    left, right = pad_z_error_mm.split(2, dim=-1)
    pad_mask = support.repeat_interleave(2, dim=-1)
    pelvis_relative = (pad_z_error_mm - pelvis_z_error_mm[:, None]).abs()
    return dict(
        bilateral_pad_delta_abs_mm=(left - right).abs()[support.all(dim=-1)],
        pelvis_to_support_pad_abs_mm=pelvis_relative[pad_mask],
    )


def pose_errors(angles, reference, translation, reference_translation, model_to_chair):
    """Compare pelvis tilt, full orientation and root translation in calibrated axes."""
    predicted, truth = axis_angle_to_matrix(angles), axis_angle_to_matrix(reference)
    axes = model_to_chair.to(angles)
    local_up = predicted.transpose(-2, -1) @ axes[2]
    reference_up = truth.transpose(-2, -1) @ axes[2]
    change = predicted @ truth.transpose(-2, -1)
    skew = torch.stack((change[:, 2, 1] - change[:, 1, 2], change[:, 0, 2] - change[:, 2, 0],
                        change[:, 1, 0] - change[:, 0, 1]), dim=-1)
    cos_twice = change.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.
    delta = (translation - reference_translation) @ axes.T * 1000.
    return dict(root_tilt_deg=_angle_deg(local_up, reference_up),
                root_rotation_deg=torch.rad2deg(torch.atan2(skew.norm(dim=-1), cos_twice)),
                scene_xy_mm=delta[:, :2].norm(dim=-1), scene_z_abs_mm=delta[:, 2].abs())


def _stats(values):
    return dict(count=values.numel(), mean=float(values.mean()) if values.numel() else None)


def _mesh_outcomes(rows, support_counts):
    result = {}
    for key, count in (("both", 2), ("single", 1)):
        matched = [row for row, support in zip(rows, support_counts, strict=True) if support == count]
        result[key] = dict(count=len(matched), support_pass=sum(row["planted"] for row in matched),
                           joint=sum(joint_ok(row) for row in matched),
                           physical=sum(physical(row) for row in matched),
                           floor_gt_5=sum(row["floor_hit"] > 5. for row in matched))
    assert sum(group["count"] for group in result.values()) == len(rows)
    return result


def diagnostics(model_to_chair, dataset, original, normal):
    rows, verified = original["cases"], normal["cases"]
    assert [row["id"] for row in rows] == [row["id"] for row in verified]
    pad_z = dataset.t.new_tensor([[pad["height_error_mm"] for pad in row["pads"]] for row in verified])
    pelvis_z = (dataset.t.new_tensor([row["joints"][0][2] for row in rows]) - dataset.joints[:, 0, 2]) * 1000.
    support = torch.tensor([[side in dataset.support[row["id"]] for side in ("left", "right")]
                            for row in rows], device=dataset.t.device)
    assert all([pad["expected_support"] for pad in row["pads"]] == list(active)
               for row, active in zip(verified, support.repeat_interleave(2, dim=1).tolist(), strict=True))
    relative = relative_errors(pad_z, pelvis_z, support)
    pose = pose_errors(dataset.q.new_tensor([row["pose"][0] for row in rows]), dataset.q[:, 0],
                       dataset.t.new_tensor([row["translation"] for row in rows]), dataset.t, model_to_chair)
    return dict(**{name: _stats(values) for name, values in (relative | pose).items()},
                by_support=_mesh_outcomes(rows, support.sum(dim=-1).tolist()))


def _load_selection(path):
    protocol_file = path / "protocol.json"
    selection = read(path / "selection.json")
    assert selection["protocol_sha256"] == digest(protocol_file)
    for relative, value in read(protocol_file)["hashes"].items():
        assert digest(HERE.parent / relative) == value, relative
    return selection


@torch.no_grad()
def audit(control_only=False):
    old_selection = _load_selection(PRIOR)
    old_evaluation = read(PRIOR / "evaluation.json")
    old_decision = read(PRIOR / "decision.json")
    assert old_evaluation["protocol_sha256"] == old_selection["protocol_sha256"]
    assert old_decision["selection_sha256"] == digest(PRIOR / "selection.json")
    assert old_decision["evaluation_sha256"] == digest(PRIOR / "evaluation.json")
    if not control_only:
        selected = _load_selection(RESULTS)
    assert read(height.PROTOCOL)["hashes"] == height.manifest()
    runtime, source, norm, _ = height.engine()
    data, pairs = height.prepare(runtime)
    rows = {split: [item["row"]["id"] for item in dataset.items] for split, dataset in data.items()}
    assert rows == read(height.PROTOCOL)["rows"]
    modes = {}
    for seed in height.SEEDS:
        model = height.Pilot(runtime, source, norm, data, seed, "C")
        model.head.eval()
        for group in GROUPS[:1] if control_only else GROUPS:
            known = group == "control"
            path = PRIOR if known else RESULTS
            folder = path / group / f"seed_{seed}"
            receipt, receipt_hash = run_receipt(folder, group, seed, old_selection if known else selected, model)
            baseline = old_selection["modes"]["control"][height.SEEDS.index(seed)]
            assert all(receipt[key] == baseline[key] for key in ("initial_sha256", "schedule_sha256"))
            prior = old_evaluation["modes"][group][str(seed)] if known else None
            assert prior is None or prior["run_sha256"] == receipt_hash
            report_by_tag = {"run_sha256": receipt_hash}
            checkpoint_cache = {}
            for tag, step, weight_hash in (
                ("selected", receipt["selected"]["step"], receipt["selected"]["sha256"]),
                ("final", receipt["history"][-1]["step"], receipt["final_sha256"]),
            ):
                weight = folder / f"{tag}.pt"
                archive = folder / f"{tag}.json"
                archive_hash = digest(archive)
                assert digest(weight) == weight_hash
                assert tag != "selected" or path.parent / receipt["selected"]["path"] == weight
                if prior is not None:
                    assert prior[tag]["checkpoint_sha256"] == weight_hash
                    assert prior[tag]["recorded_meshes_sha256"] == archive_hash
                prior_result = checkpoint_cache.get((weight_hash, archive_hash))
                if prior_result is None:
                    model.head.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
                    report = read(archive)
                    raw = {}
                    for split in SPLITS:
                        values = model.emit(split)
                        saved = report[split]["cases"]
                        assert [row["id"] for row in saved] == rows[split]
                        assert values.shape == (len(saved), 69) and torch.isfinite(values).all()
                        torch.testing.assert_close(values, values.new_tensor([row["raw_69"] for row in saved]),
                                                   atol=0., rtol=0.)
                        raw[split] = values
                    if prior is None:
                        normal = {key: normal_checks(runtime, norm, model, data[key], report[key]) for key in SPLITS}
                        swap = swap_checks(runtime, norm, model, data, pairs, report["response"])
                    else:
                        normal, swap = prior[tag]["normal"], prior[tag]["swap"]
                    for key in SPLITS:
                        normal[key]["diagnostics"] = diagnostics(runtime.body.model_to_chair, data[key],
                                                                  report[key], normal[key])
                    add_direction_metrics(model, data, pairs, raw["role_val"], report["role_val"]["cases"], swap)
                    prior_result = dict(normal=normal, swap=swap)
                    checkpoint_cache[(weight_hash, archive_hash)] = prior_result
                report_by_tag[tag] = dict(step=step, checkpoint_sha256=weight_hash,
                                          recorded_meshes_sha256=archive_hash, **prior_result)
                val = prior_result["normal"]["fixed_val"]
                diag = val["diagnostics"]
                print(group, seed, tag, step, "planted", val["support_pass"], "strict", val["joint"],
                      "bilateral MAE", round(diag["bilateral_pad_delta_abs_mm"]["mean"], 3),
                      "root tilt", round(diag["root_tilt_deg"]["mean"], 3), flush=True)
            modes.setdefault(group, {})[str(seed)] = report_by_tag
    if not control_only:
        persist(RESULTS / "evaluation.json", dict(
            protocol_sha256=selected["protocol_sha256"],
            selection_sha256=digest(RESULTS / "selection.json"),
            prior_sha256={name: digest(PRIOR / f"{name}.json") for name in ("protocol", "selection", "evaluation", "decision")},
            audit_source_sha256=digest(Path(__file__)), check_output_sha256=digest(ANCHOR / "check_output.py"),
            direction_source_sha256=digest(VERTICAL / "review_vertical.py"), cohort_ids={s: rows[s] for s in SPLITS},
            modes=modes))
    return modes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    audit(control_only=args.control_only)
