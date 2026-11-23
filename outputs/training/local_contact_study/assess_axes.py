"""Evaluate three intentional single-factor partitions after formal selection is locked."""
from collections import Counter
from pathlib import Path

import torch

from assess_local import load_checkpoint, measure
from assess_margin import brief
from contact_model import INPUT_WIDTH, with_geometry
from direct_model import digest, feet, read, write
from local_data import HERE, LOCATOR, MODES, PARENT, captures, engine, starting_model, starts

AXES = {
    "camera": ("camera", "Same pose, furniture and palette as training; new calibrated views."),
    "pose": ("pose", "New pose families; same furniture, palette and three train views."),
    "geometry": ("geometry", "Same pose, palette and three train views; new rear brace away from contact."),
}


def dataset_partitions(root, split):
    manifest = root / "references" / f"{split}.json"
    receipt = root / "captures" / f"{split}.json"
    frames = read(manifest)["examples"]
    rendered = read(receipt)
    assets = {row["furniture"] for row in frames}
    assert rendered["manifest"] == digest(manifest) and set(rendered["rigs"]) == assets
    result = {
        "family": {r["paired_family"] for r in frames},
        "pose": {r["reference_sha256"]["pose.npz"] for r in frames},
        "geometry": {str(feet.geometry(root / "furniture" / key)["collision_boxes"]) for key in assets},
        "camera": {str((c["K"], c["R"], c["t"])) for rig in rendered["rigs"].values() for c in rig},
    }
    return frames, result, {str(manifest): digest(manifest), str(receipt): digest(receipt)}


def check_overlap(axis, frames, keys, baseline):
    assert len(frames) == 16 and all(row["shift"] == axis for row in frames)
    kind = Counter(row["pair_type"] for row in frames)
    assert kind == ({"far":16} if axis=="geometry" else {"near":8,"far":8})
    disjoint = {"geometry":{"geometry"}, "camera":{"camera"}, "pose":{"family","pose"}}[axis]
    results = {}
    for name, records in keys.items():
        overlap = records & baseline[name]
        assert overlap == (set() if name in disjoint else records), (axis, name, len(overlap), len(records))
        results[name] = {"total":len(records), "seen_in_train":len(overlap)}
    return dict(unique_reference_rows=len(frames), paired_families=len(keys["family"]),
                pair_types=dict(kind), overlap=results, scope=AXES[axis][1])


def summary(row):
    return dict(**brief(row), metrics=row["all"], contact=row["contact"], pair_kind=row["pair_kind"],
                geometry_probe=row["geometry_probe"])


@torch.no_grad()
def run():
    seal = HERE / "results" / "selection.json"
    choice = read(seal)
    assert choice["stage"] == "formal"
    assert digest(PARENT) == choice["parent_sha256"] and digest(LOCATOR) == choice["locator_sha256"]
    assert all(digest(HERE / name) == sha for name, sha in choice["scripts"].items())
    receipt = HERE / "results" / choice["receipt"]
    assert digest(receipt) == choice["receipt_sha256"]
    sealed_inputs = {Path(k):v for k,v in read(receipt).items()}
    train, partition, train_receipt = dataset_partitions(HERE, "train")
    assert len(train) == 288 and all(sealed_inputs[Path(file)] == stamp for file, stamp in train_receipt.items())

    runtime, source, norm, locator = engine()
    start = starts()
    axes = {}
    for axis in AXES:
        root = HERE / "axis" / axis
        frames, current, photo_receipt = dataset_partitions(root, "blind")
        metadata = check_overlap(axis, frames, current, partition)
        raw, _, _ = captures(runtime, locator, ((root, "blind"),))[0]
        assert len(raw.items) == 32
        assert all(raw.receipt[file] == stamp for file, stamp in photo_receipt.items())
        axes[axis] = with_geometry(raw), metadata

    weights = {k:choice["modes"][k]["trials"] for k in MODES}
    representative = {k:choice["modes"][k]["representative"]["seed"] for k in MODES}
    parent_rep = read(PARENT)["modes"]["control"]["representative"]["seed"]
    representative["prior"] = parent_rep
    weights["prior"] = list(start[0].values())
    assert set(weights) == set(representative)
    results = {axis:dict(metadata=metadata, receipts=data.receipt, representatives={}, by_seed={}) 
               for axis,(data,metadata) in axes.items()}
    for mode in ("prior", *MODES):
        assert len(weights[mode]) == 3
        for row in weights[mode]:
            seed = row["seed"]
            if mode == "prior":
                prior = starting_model(source, seed, start)
                predict = lambda tokens: prior(tokens[..., :INPUT_WIDTH])
            else:
                predict = load_checkpoint(source, runtime, norm, start, HERE, row)
            for axis, (data, _) in axes.items():
                value = measure(runtime, predict, norm, data)
                assert value["all"]["pose"]["total"] == 32
                result = results[axis]
                values = summary(value)
                result["by_seed"].setdefault(str(seed), {})[mode] = values
                if seed == representative[mode]:
                    result["representatives"][mode] = dict(seed=seed, **values, cases=value["cases"])
                print(axis, mode, seed, brief(value), value["geometry_probe"], flush=True)
    for output in results.values():
        assert set(output["representatives"]) == {"prior", *MODES}
        assert all(set(rows) == {"prior", *MODES} for rows in output["by_seed"].values())
    report = dict(selection_sha256=digest(seal), script_sha256=digest(Path(__file__)),
                  representatives=representative, axes=results)
    write(HERE / "results" / "axis_evaluation.json", report)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()

