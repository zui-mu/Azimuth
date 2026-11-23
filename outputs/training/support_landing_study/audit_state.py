"""Audit whether the learned support labels transfer to the family-disjoint set."""
from collections import Counter

import torch

from train_state import (HERE, PROTOCOL, RESULTS, engine, freeze_features, labels, make_geometry_probe,
                         prepare, SupportStateHead)
from direct_model import digest, read, write

CLASS = {(True, True): "both", (True, False): "left_only", (False, True): "right_only",
         (False, False): "neither"}


def classification(logits, truth):
    observed = logits >= 0
    lookup = [(CLASS[tuple(x)], CLASS[tuple(y)]) for x, y in zip(truth.tolist(), observed.tolist(), strict=True)]
    grid = {label: dict(Counter(predicted for actual, predicted in lookup if actual == label))
            for label in CLASS.values()}
    return dict(cases=len(truth), exact=int((observed == truth).all(1).sum()), confusion=grid)


@torch.no_grad()
def main():
    selection = RESULTS / "training_selection.json"
    metadata = read(selection)
    assert metadata["protocol_sha256"] == digest(PROTOCOL)
    runtime, source, norm, _ = engine()
    data, _ = prepare(runtime)
    scores = {}
    for mode in ("B", "C"):
        scores[mode] = {}
        for trial in metadata["modes"][mode]:
            backbone, parent_hash = make_geometry_probe(runtime, source, norm, trial["seed"], "base")
            assert parent_hash == trial["parent_sha256"]
            features = {name: freeze_features(backbone, data[name])[1] for name in ("train", "role_val")}
            head = SupportStateHead(features["train"].shape[1], backbone.head.normalizer.normalized_shape[0],
                                    len(backbone.previous.indices), mode == "C").eval()
            selected = HERE / trial["selected"]["path"]
            final = selected.with_name("final.pt")
            assert digest(selected) == trial["selected"]["sha256"] and digest(final) == trial["final_sha256"]
            value = {}
            for name, path in (("selected", selected), ("final", final)):
                head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                value[name] = {split: classification(head(signal)[1], labels(data[split]))
                               for split, signal in features.items()}
                print(mode, trial["seed"], name, [(k, v["exact"], v["cases"]) for k, v in value[name].items()],
                      flush=True)
            scores[mode][str(trial["seed"])] = value
    write(RESULTS / "state_generalization.json", dict(selection_sha256=digest(selection), scores=scores))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
