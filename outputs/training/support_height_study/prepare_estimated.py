"""Cache independent image-derived heights and support flags for frozen-decoder swaps."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
LANDING = HERE.with_name("support_landing_study")
DIAGNOSTIC = HERE.with_name("crossbar_diagnostic_study")
sys.path[:0] = [str(LANDING), str(DIAGNOSTIC)]

from train_state import engine, freeze_features, make_geometry_probe, prepare
from state_head import SupportStateHead
from direct_model import digest, read, write
from visible_probe import LABELS, build_visibility, triangulated_observations

SPLITS = ("fixed_val", "role_val")
SELECTION = LANDING / "results/training_selection.json"
PRIOR_PROTOCOL = LANDING / "results/training_protocol.json"
CACHE = HERE / "estimated_inputs.pt"
RECEIPT = HERE / "estimated_inputs.json"


def floor_relative(points, floors, valid):
    """Return signed metres above the registered floor; missing values carry a separate mask."""
    return (points[..., 2] - floors[:, None]).masked_fill(~valid, 0.)


def names(data):
    return [item["row"]["id"] for item in data.items]


def cues(runtime, datasets):
    result, refs = {}, {}
    for split, data in datasets.items():
        ids = names(data)
        points = build_visibility(
            data, list(range(len(ids))), (0, 1, 2),
            template=runtime.body.template, faces=runtime.body.faces, weights=runtime.body.weights,
        )
        locator, native = triangulated_observations(points, "predicted_native")
        matched, common = triangulated_observations(points, "predicted")
        _, reference_common = triangulated_observations(points, "reference")
        torch.testing.assert_close(common, reference_common)
        n = len(LABELS) - 4
        truth = points.reference_xyz[:, n:]
        native = native[:, n:]
        common = common[:, n:]
        floors = torch.tensor([data.assets[item["row"]["furniture"]]["floor_z"] for item in data.items],
                              dtype=truth.dtype)
        result[split] = dict(ids=ids, height_m=floor_relative(locator[:, n:], floors, native), height_valid=native,
                             view_confidence=points.predicted_confidence[:, :, n:],
                             matched_height_m=floor_relative(matched[:, n:], floors, common), matched_valid=common,
                             reference_height_m=floor_relative(truth, floors, torch.ones_like(native)),
                             support_probability={}, support_flag={})
        for item in data.items:
            row = item["row"]
            refs[row["id"]] = row["reference_sha256"]["mesh.npz"]
    return result, refs


def prior_support(runtime, source, norm, datasets, result, selection):
    weights = {}
    for trial in selection["modes"]["C"]:
        seed = str(trial["seed"])
        backbone, parent_sha = make_geometry_probe(runtime, source, norm, trial["seed"], "base")
        assert parent_sha == trial["parent_sha256"]
        features = {split: freeze_features(backbone, data)[1] for split, data in datasets.items()}
        head = SupportStateHead(
            features["fixed_val"].shape[1], backbone.head.normalizer.normalized_shape[0],
            len(backbone.previous.indices), True,
        ).eval()
        relative = trial["selected"]["path"]
        weight_path = LANDING / relative
        chosen_hash = digest(weight_path)
        assert chosen_hash == trial["selected"]["sha256"]
        head.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
        for split, signal in features.items():
            prob = head(signal)[1].sigmoid()
            assert prob.shape == (len(result[split]["ids"]), 2) and torch.isfinite(prob).all()
            result[split]["support_probability"][seed] = prob
            result[split]["support_flag"][seed] = prob >= .5
        reference_records = read(weight_path.with_suffix(".json"))["role_val"]["cases"]
        assert [row["id"] for row in reference_records] == result["role_val"]["ids"]
        torch.testing.assert_close(result["role_val"]["support_probability"][seed],
                                   torch.tensor([row["predicted_support"] for row in reference_records]))
        weights[seed] = dict(path=relative, sha256=chosen_hash, parent_sha256=parent_sha)
    return weights


def height_audit(data):
    summary = {}
    for split, values in data.items():
        rows = {}
        true_height = values["reference_height_m"]
        for mode, heights, mask in (
            ("native", values["height_m"], values["height_valid"]),
            ("matched", values["matched_height_m"], values["matched_valid"]),
        ):
            errors = (heights[mask] - true_height[mask]) * 1000.
            row = dict(valid=int(mask.sum()), total=mask.numel(), all_pads_available_rows=int(mask.all(1).sum()),
                       mae_mm=errors.abs().mean().item() if len(errors) else None,
                       signed_mean_mm=errors.mean().item() if len(errors) else None)
            rows[mode] = row
        summary[split] = rows
    return summary


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    selection = read(SELECTION)
    protocol = read(PRIOR_PROTOCOL)
    assert selection["protocol_sha256"] == digest(PRIOR_PROTOCOL)
    assert not CACHE.exists() and not RECEIPT.exists(), "Existing estimated-input seal is available"
    runtime, source, norm, _ = engine()
    data, _ = prepare(runtime)
    datasets = {key: data[key] for key in SPLITS}
    for key, value in datasets.items():
        assert names(value) == protocol["rows"][key]
    result, refs = cues(runtime, datasets)
    weights = prior_support(runtime, source, norm, datasets, result, selection)
    temp = CACHE.with_suffix(".partial")
    torch.save(result, temp)
    temp.replace(CACHE)
    audit = height_audit(result)
    write(RECEIPT, dict(estimated_sha256=digest(CACHE), prior_height_code_sha256=digest(DIAGNOSTIC / "visible_probe.py"),
                        support_selection_sha256=digest(SELECTION), support_protocol_sha256=digest(PRIOR_PROTOCOL),
                        producer_sha256=digest(Path(__file__)), reference_mesh_sha256=refs, support_weights=weights,
                        height_labels=list(LABELS[-4:]), support_labels=["left", "right"], rows=audit,
                        semantics="Native mode uses locator coordinates and confidence only. Matched and reference fields"
                                  " use reference meshes solely for the explicitly labeled offline diagnostic. Heights"
                                  " are metres above the registered scene floor; validity is separate from zero height."))
    print("verified", digest(CACHE), {split: len(values["ids"]) for split, values in result.items()}, flush=True)
    print(audit, flush=True)


if __name__ == "__main__":
    main()
