"""Measure in-sample representation with the last affine pose layer only."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
COUPLED = TRAINING / "normal_coupled_study"
SOURCE = COUPLED / "results"
sys.path[:0] = [
    str(TRAINING / "support_height_study"),
    str(TRAINING / "normal_support_diagnostic"),
]

import training as prior
from oracle_replay import HEAD, score, summarize


def minimum_norm_affine(features, residual):
    """Fit a minimum-norm bias and weight correction in float64."""
    if (features.ndim != 2 or residual.ndim != 2 or not len(features)
            or len(features) != len(residual)):
        raise ValueError("Expected nonempty feature and residual matrices with the same row count.")
    features, residual = features.double(), residual.double()
    design = torch.cat((features, features.new_ones((len(features), 1))), dim=1)
    u, spectrum, vh = torch.linalg.svd(design, full_matrices=False)
    tol = max(design.shape) * torch.finfo(design.dtype).eps * spectrum[0]
    rank = int((spectrum > tol).sum())
    scaled = (u[:, :rank].T @ residual) / spectrum[:rank, None]
    return vh[:rank].T @ scaled, spectrum, rank


def source_receipt():
    protocol_file = SOURCE / "protocol.json"
    selection_file = SOURCE / "selection.json"
    protocol = prior.read(protocol_file)
    selection = prior.read(selection_file)
    assert selection["protocol_sha256"] == prior.digest(protocol_file)
    for name, sha in protocol["hashes"].items():
        assert prior.digest(TRAINING / name) == sha, name
    assert prior.read(prior.PROTOCOL)["hashes"] == prior.manifest()
    assert protocol["rows"] == prior.read(prior.PROTOCOL)["rows"]
    return selection, protocol["rows"]


def selected_bilateral(dataset):
    return [i for i, item in enumerate(dataset.items)
            if set(dataset.support[item["row"]["id"]]) == {"left", "right"}]


def residual_report(estimated, exact):
    residual = (estimated - exact).double()
    return dict(
        rms_normalized=float(residual.square().mean().sqrt()),
        max_abs_normalized=float(residual.abs().max()),
    )


@torch.no_grad()
def run():
    selection, locked_rows = source_receipt()
    runtime, source, norm, _ = prior.engine()
    data, _ = prior.prepare(runtime)
    ids = {}
    for split in ("fixed_train", "fixed_val"):
        current = data[split]
        assert [x["row"]["id"] for x in current.items] == locked_rows[split]
        ids[split] = selected_bilateral(current)
        assert len(ids[split]) == 16

    train = data["fixed_train"]
    train_ids = ids["fixed_train"]
    exact = (prior.pack_pose(train.q, train.t) - norm["mean"]) / norm["scale"]
    exact = exact[train_ids]
    exact_score = score(runtime, norm, train, train_ids, exact)
    assert all(x["planted"] and x["strict"] for x in exact_score)
    results = {}
    for seed, receipt in zip(prior.SEEDS, selection["modes"]["coupled"], strict=True):
        assert receipt["seed"] == seed and receipt["history"][-1]["step"] == 360
        folder = SOURCE / "coupled" / f"seed_{seed}"
        assert prior.read(folder / "run.json") == receipt
        weights = folder / "final.pt"
        assert prior.digest(weights) == receipt["final_sha256"]
        model = prior.Pilot(runtime, source, norm, data, seed, "C")
        assert model.parent_sha == receipt["parent_sha256"]
        assert tuple(sorted(model.indices.tolist())) == HEAD
        model.head.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        model.head.eval()
        archive_file = folder / "final.json"
        archive = prior.read(archive_file)
        for split in ("fixed_train", "fixed_val"):
            rows = archive[split]["cases"]
            assert [x["id"] for x in rows] == locked_rows[split]
            raw = model.emit(split)
            torch.testing.assert_close(raw, raw.new_tensor([row["raw_69"] for row in rows]), atol=0., rtol=0.)

        layer = model.head.pose[-1]
        received = []
        hook = layer.register_forward_pre_hook(lambda _layer, inputs: received.append(inputs[0].detach()))
        try:
            baseline = model.emit("fixed_train", train_ids)
        finally:
            hook.remove()
        assert len(received) == 1
        features = received[0]
        original_layer = {name: value.clone() for name, value in layer.state_dict().items()}
        active = model.indices
        assert features.shape == (16, layer.in_features)
        assert torch.isfinite(features).all()
        delta, spectrum, rank = minimum_norm_affine(features, exact[:, active] - baseline[:, active])
        layer.weight.add_(delta[:-1].T.to(layer.weight))
        layer.bias.add_(delta[-1].to(layer.bias))
        fitted = model.emit("fixed_train", train_ids)
        assert fitted.shape == exact.shape and torch.isfinite(fitted).all()
        unaffected = sorted(set(range(fitted.shape[1])) - set(HEAD))
        torch.testing.assert_close(fitted[:, unaffected], baseline[:, unaffected], atol=0., rtol=0.)
        layer.load_state_dict(original_layer)
        torch.testing.assert_close(model.emit("fixed_train", train_ids), baseline, atol=0., rtol=0.)

        head_bound = baseline.clone()
        head_bound[:, active] = exact[:, active]
        base_score = score(runtime, norm, train, train_ids, baseline)
        fitted_score = score(runtime, norm, train, train_ids, fitted)
        head_score = score(runtime, norm, train, train_ids, head_bound)
        result = dict(
            source_sha256=receipt["final_sha256"],
            source_archive_sha256=prior.digest(archive_file),
            rank=rank,
            singular_values=spectrum.tolist(),
            condition_nonzero=float(spectrum[0] / spectrum[rank - 1]),
            correction_norm=float(delta.norm()),
            initial_affine_norm=float(torch.cat((original_layer["weight"], original_layer["bias"][:, None]), dim=1).norm()),
            before_residual=residual_report(baseline[:, active], exact[:, active]),
            fitted_residual=residual_report(fitted[:, active], exact[:, active]),
            before=summarize(base_score, base_score),
            fitted=summarize(fitted_score, base_score),
            active_oracle=summarize(head_score, base_score),
            full_oracle=summarize(exact_score, base_score),
            case_rows=dict(before=base_score, fitted=fitted_score, active_oracle=head_score, full_oracle=exact_score),
            predicted_raw_69=dict(before=baseline.tolist(), fitted=fitted.tolist(),
                                  active_oracle=head_bound.tolist(), full_oracle=exact.tolist()),
        )
        results[str(seed)] = result
        print(seed, "rank", rank, "cond", result["condition_nonzero"], "normalized residual",
              result["fitted_residual"]["max_abs_normalized"], "planted",
              [result[name]["planted"] for name in ("before", "fitted", "active_oracle", "full_oracle")],
              "strict", [result[name]["strict"] for name in ("before", "fitted", "active_oracle", "full_oracle")],
              flush=True)

    prior.persist(HERE / "capacity.json", dict(
        interpretation="In-sample affine interpolation using known reference outputs. No held-out data enter the fit.",
        train_ids=[locked_rows["fixed_train"][i] for i in train_ids],
        reference_source_sha256=prior.digest(SOURCE / "selection.json"),
        script_sha256=prior.digest(Path(__file__)),
        results=results,
    ))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run()
