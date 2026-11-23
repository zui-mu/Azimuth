"""Train two C continuations with identical draws except for four examples per step."""
from hashlib import sha256
from time import perf_counter

import torch

from bench_data import HERE, ORIGINAL, bench_capture, capture, merged, verify_disjoint
from direct_data import ARCHIVE, TRIPLES
from direct_model import digest, loaded, model_inputs, read, write
import train_direct as core

RESULTS = HERE / "results"
STEPS = 400
MODES = ("original_data", "bench_data")


def trial(runtime, source, norms, start, old, new, val, neutral, mode):
    seed = start["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 2270)
    model = loaded(source, start, "C").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00009, weight_decay=.003)
    data = merged(old, new) if mode == "bench_data" else old
    triples = torch.tensor(TRIPLES)
    log, chosen = [], None
    draws, used = sha256(), sha256()
    dest = RESULTS / mode / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    for step in range(1, STEPS + 1):
        old_draw = torch.randint(len(old.items), (8,), generator=rng)
        bench_draw = torch.randint(len(new.items), (4,), generator=rng) + len(old.items)
        views = triples[torch.randint(len(triples), (8,), generator=rng)]
        replace = mode == "bench_data"
        take = torch.cat((old_draw[:4], bench_draw)) if replace else old_draw
        draws.update(old_draw.numpy().tobytes() + bench_draw.numpy().tobytes() + views.numpy().tobytes())
        used.update(take.numpy().tobytes() + views.numpy().tobytes())
        loss = core.loss(runtime, data, model, norms, take, views, True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            rows = core.evaluate(runtime, model.eval(), norms, val, neutral)
            older = [r for r in rows if not r["asset"].startswith("bench_support_")]
            newer = [r for r in rows if r["asset"].startswith("bench_support_")]
            entry = dict(step=step, loss=float(loss.detach()), metrics=core.summarize(rows),
                         old_val=core.summarize(older), bench_val=core.summarize(newer))
            if chosen is None or core.rank(entry) < core.rank(chosen):
                chosen = entry
                torch.save(model.state_dict(), dest / "weights.pt")
            log.append(entry)
            model.train()
            print(mode, seed, step, "joint pass old/new", entry["old_val"]["match_contact"],
                  entry["bench_val"]["match_contact"], flush=True)
    weights = dest / "weights.pt"
    result = dict(**chosen, history=log, seed=seed, path=weights.relative_to(HERE).as_posix(),
                  sha256=digest(weights), start_sha256=start["sha256"], schedule=draws.hexdigest(),
                  training_samples=used.hexdigest())
    write(dest / "training.json", result)
    return result


def run():
    begin = perf_counter()
    original = ORIGINAL / "results/selection.json"
    source_record = read(original)
    assert all(digest(ORIGINAL / path) == stamp for path, stamp in source_record["sealed"].items())
    runtime, source, norms = model_inputs()
    old, val = (capture(runtime, split) for split in ("train", "val"))
    assert old.receipt | val.receipt == source_record["receipt"]
    bench = bench_capture(runtime, "train")
    extra = bench_capture(runtime, "val")
    verify_disjoint(bench, extra)
    for existing in (old, val):
        for current in (bench, extra):
            verify_disjoint(existing, current)
    validation = merged(val, extra)
    neutral = core.neutrals(val, ARCHIVE) | extra.neutral
    print("images grouped by appearance", len(old.items), len(bench.items), len(val.items), len(extra.items), flush=True)
    modes = {}
    for mode in MODES:
        runs = [trial(runtime, source, norms, start, old, bench, validation, neutral, mode)
                for start in source_record["results"]["C"]["trials"]]
        modes[mode] = dict(trials=runs, representative=sorted(runs, key=core.rank)[1])
    a, b = (modes[mode]["trials"] for mode in MODES)
    for control, enriched in zip(a, b, strict=True):
        assert control["schedule"] == enriched["schedule"]
        assert control["training_samples"] != enriched["training_samples"]
    write(RESULTS / "selection.json", dict(modes=modes, train_val_receipt=old.receipt | val.receipt | bench.receipt | extra.receipt,
          source_selection_sha256=digest(original), elapsed_seconds=perf_counter()-begin,
          sealed={name:digest(HERE / name) for name in ("plan.md", "build_benches.py", "render_benches.py",
                                                        "bench_data.py", "train_bench.py", "assess_bench.py")}))
    print("six models frozen", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
