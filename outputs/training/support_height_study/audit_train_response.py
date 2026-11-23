"""Measure controlled cue response on the actual training role pairs."""
import torch

from training import HERE, RESULTS, PROTOCOL, Pilot, engine, prepare
from direct_model import digest, read, write


@torch.no_grad()
def main():
    selection = RESULTS / "selection.json"
    record = read(selection)
    assert record["protocol_sha256"] == digest(PROTOCOL)
    runtime, source, norm, _ = engine()
    data, pairs = prepare(runtime)
    # Pilot.response expects the role evaluation key. This separate audit
    # fills it with the already-used training rows instead.
    train_only = dict(train=data["train"], role_val=data["train"])
    responses = {}
    for mode, runs in record["modes"].items():
        responses[mode] = {}
        for row in runs:
            model = Pilot(runtime, source, norm, train_only, row["seed"], mode)
            assert model.parent_sha == row["parent_sha256"]
            selected = HERE / row["selected"]["path"]
            final = selected.with_name("final.pt")
            assert digest(selected) == row["selected"]["sha256"] and digest(final) == row["final_sha256"]
            measurements = {}
            for tag, path in (("selected", selected), ("final", final)):
                model.head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                measurements[tag] = model.response(pairs["role_train"])
            responses[mode][str(row["seed"])] = measurements
            print(mode, row["seed"], [(tag, value["passes_with_fixed"], value["median_ratio"])
                                      for tag, value in measurements.items()], flush=True)
    write(RESULTS/"training_response.json",dict(selection_sha256=digest(selection),modes=responses))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
