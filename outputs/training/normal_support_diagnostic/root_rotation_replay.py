"""Isolate native root rotation from horizontal translation in the mesh replay."""
from pathlib import Path

import torch

from oracle_replay import HERE, HEAD, LEGS, RUNS, load_group, prior, replace, score, summarize
from azimuth.body import axis_angle_to_matrix


ROOT_ORIENTATION = (0, 1, 2)
SCENE_Z = (67,)
GROUPS = {
    "reference_rootrot": ROOT_ORIENTATION,
    "reference_z_rootrot": tuple(sorted(SCENE_Z + ROOT_ORIENTATION)),
    "reference_z_rootrot_legs": tuple(sorted(SCENE_Z + ROOT_ORIENTATION + LEGS)),
}


def root_tilt_error_deg(predicted, reference, norm):
    convert = lambda a: axis_angle_to_matrix(a[:, :3] * norm["scale"][:3] + norm["mean"][:3])
    a, b = convert(predicted)[:, 1, :], convert(reference)[:, 1, :]
    sine = torch.linalg.cross(a, b).norm(dim=1)
    cosine = (a * b).sum(dim=1)
    return torch.rad2deg(torch.atan2(sine, cosine)).tolist()


@torch.no_grad()
def main():
    prior_protocol = prior.read(prior.PROTOCOL)
    assert prior_protocol["hashes"] == prior.manifest()
    runtime, source, norm, _ = prior.engine()
    data, _ = prior.prepare(runtime)
    torch.testing.assert_close(runtime.body.model_to_chair[2],
                               runtime.body.model_to_chair.new_tensor([0., 1., 0.]), atol=0., rtol=0.)
    expected = prior_protocol["rows"]["fixed_val"]
    dataset = data["fixed_val"]
    ids = list(range(len(dataset.items)))
    assert [x["row"]["id"] for x in dataset.items] == expected and len(ids) == 24
    reference = (prior.pack_pose(dataset.q, dataset.t) - norm["mean"]) / norm["scale"]
    selection = {}
    source_hashes = {}
    results = {name: {} for name in RUNS}
    for name, path in RUNS.items():
        selection[name], hashes = load_group(path)
        source_hashes.update(hashes)
    for seed in prior.SEEDS:
        model = prior.Pilot(runtime, source, norm, data, seed, "C")
        assert tuple(sorted(model.indices.tolist())) == HEAD
        for name, root in RUNS.items():
            folder = root / "results" / name / f"seed_{seed}"
            receipt = prior.read(folder / "run.json")
            assert receipt in selection[name]["modes"][name]
            assert receipt["parent_sha256"] == model.parent_sha
            outputs = {}
            cache = {}
            for tag in ("selected", "final"):
                weight_file = folder / f"{tag}.pt"
                weight_sha = prior.digest(weight_file)
                expected_sha = receipt["selected"]["sha256"] if tag == "selected" else receipt["final_sha256"]
                assert weight_sha == expected_sha
                model.head.load_state_dict(torch.load(weight_file, weights_only=True, map_location="cpu"))
                raw = model.emit("fixed_val")
                archived = prior.read(folder / f"{tag}.json")["fixed_val"]["cases"]
                torch.testing.assert_close(raw, raw.new_tensor([r["raw_69"] for r in archived]), atol=0., rtol=0.)
                if weight_sha not in cache:
                    output = {}
                    for variant, slots in GROUPS.items():
                        altered = replace(raw, reference, slots)
                        changed = score(runtime, norm, dataset, ids, altered)
                        assert all(r["id"] == old["id"] for r, old in zip(changed, archived, strict=True))
                        output[variant] = dict(summary=summarize(changed, archived), cases=changed)
                    cache[weight_sha] = output
                outputs[tag] = dict(step=receipt["selected"]["step"] if tag == "selected" else 360,
                                    weights_sha256=weight_sha, variants=cache[weight_sha],
                                    root_tilt_abs_deg=root_tilt_error_deg(raw, reference, norm))
                print(name, seed, tag,
                      {k: (v["summary"]["planted"], v["summary"]["strict"], v["summary"]["rescue"],
                           v["summary"]["regression"]) for k, v in cache[weight_sha].items()}, flush=True)
            results[name][str(seed)] = outputs
    output = HERE / "root_rotation_replay.json"
    prior.persist(output, dict(source_sha256=prior.digest(Path(__file__)), source_hashes=source_hashes,
                               variants=GROUPS, rows=expected, results=results))
    print("saved", output, prior.digest(output), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
