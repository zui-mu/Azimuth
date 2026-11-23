"""Vary only the camera triplets used by the sealed bilateral training pilot."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
BILATERAL = HERE.with_name("bilateral_fit_study")
RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
SEALED = BILATERAL / "results"
sys.path.insert(0, str(BILATERAL))

import run_fit as baseline
from triplet_views import ORIGINAL, NARROW, WIDE, TRAIN_TRIPLETS, prepare_views, triplet_schedule


prior = baseline.prior


def fixed_reference():
    locked = prior.read(SEALED / "protocol.json")
    assert locked["hashes"] == baseline.hashes()
    selected = prior.read(SEALED / "selection.json")
    assert selected["protocol_sha256"] == prior.digest(SEALED / "protocol.json")
    return locked, {r["seed"]:r for r in selected["modes"]["contact"]}


def hashes():
    files = [HERE / name for name in ("plan.md", "run_triplets.py", "triplet_views.py")]
    files += [SEALED / name for name in ("protocol.json", "selection.json", "camera_cross.json", "camera_wide.json")]
    from bar_data import CACHE
    from train_state import LOCK
    files.extend((CACHE, LOCK))
    return {p.relative_to(HERE.parent).as_posix(): prior.digest(p) for p in files}


def view_key(triplet):
    return "train" if triplet == ORIGINAL else triplet


def setup():
    runtime, weights, norm, data, pairs = baseline.setup()
    training, held = prepare_views(runtime, data)
    assert set(training) == set(TRAIN_TRIPLETS) and set(held) == {WIDE, NARROW}
    assert torch.equal(training[ORIGINAL].tokens, data["train"].tokens)
    data.update({view_key(triplet): dataset for triplet, dataset in training.items() if triplet != ORIGINAL})
    return runtime, weights, norm, data, pairs, training


def train_loss(runtime, norm, model, ids, raw, view, locked, contact):
    loss = prior.train_loss(runtime, norm, view, ids, raw)
    extra = baseline.extra_losses(runtime, model, ids, raw, include_root=True)
    loss = loss + sum(locked["ordinary_weights"][key] * value for key, value in extra.items())
    q, t = model.decode(raw)
    return loss + locked["contact_weight"] * contact(q, t, ids)


def lock():
    if PROTOCOL.exists():
        assert prior.read(PROTOCOL)["hashes"] == hashes()
        return
    fixed, receipts = fixed_reference()
    _, parents = baseline.source()
    runtime, weights, norm, data, pairs, training = setup()
    seed = prior.SEEDS[0]
    model = baseline.start(runtime, weights, norm, data, seed, parents[seed])
    ids = next(baseline.batches(pairs, seed))
    contact = baseline.BilateralContact(runtime.body, data["train"])
    raw = model.emit("train", ids)
    expected = baseline.ordinary_loss(runtime, norm, model, ids, raw, fixed["ordinary_weights"])
    expected = expected + fixed["contact_weight"] * contact(*model.decode(raw), ids)
    torch.testing.assert_close(expected, train_loss(runtime, norm, model, ids, raw, training[ORIGINAL],
                                                     fixed, contact), rtol=0., atol=0.)
    various = next(triplet for triplet in TRAIN_TRIPLETS if triplet != ORIGINAL)
    probe = model.emit(view_key(various), ids)
    assert not torch.equal(probe, raw)
    loss = train_loss(runtime, norm, model, ids, probe, training[various], fixed, contact)
    gradient = torch.autograd.grad(loss, list(model.head.parameters()))
    assert torch.isfinite(loss) and all(torch.isfinite(g).all() for g in gradient)
    assert baseline.STEPS == fixed["steps"] and baseline.LEARNING_RATE == fixed["lr"]
    schedule_counts = {}
    for seed in prior.SEEDS:
        counts = Counter(triplet_schedule(seed, baseline.STEPS))
        assert set(counts) == set(TRAIN_TRIPLETS) and set(counts.values()) == {13, 14}
        schedule_counts[str(seed)] = {",".join(map(str, k)): v for k,v in sorted(counts.items())}
    RESULTS.mkdir(exist_ok=True)
    prior.persist(PROTOCOL, dict(hashes=hashes(), seeds=prior.SEEDS, steps=baseline.STEPS,
                  lr=baseline.LEARNING_RATE, evaluation_steps=baseline.EVAL_STEPS,
                  original=ORIGINAL, held=[NARROW, WIDE], train_triplets=TRAIN_TRIPLETS,
                  view_count=schedule_counts, labels=fixed["labels"], selected_pairs=fixed["selected_pairs"],
                  ordinary_weights=fixed["ordinary_weights"], contact_weight=fixed["contact_weight"],
                  fixed_runs={str(seed): receipt["weight_sha256"] for seed,receipt in receipts.items()}))
    print("locked", prior.digest(PROTOCOL), "18 training and 2 held triplets", flush=True)


def trial(seed):
    locked = prior.read(PROTOCOL)
    assert locked["hashes"] == hashes()
    fixed, reference = fixed_reference()
    _, parents = baseline.source()
    runtime, weights, norm, data, pairs, training = setup()
    parent = parents[seed]
    model = baseline.start(runtime, weights, norm, data, seed, parent)
    dest = RESULTS / "multi" / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "run.json"
    if receipt.exists():
        saved = prior.read(receipt)
        assert saved["protocol_sha256"] == prior.digest(PROTOCOL)
        assert saved["weight_sha256"] == prior.digest(dest / "final.pt")
        return
    initialization = prior.digest_state(model.head)
    assert initialization == reference[seed]["initial_sha256"]
    contact = baseline.BilateralContact(runtime.body, data["train"])
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=baseline.LEARNING_RATE, weight_decay=.004)
    pose_schedule = sha256()
    view_schedule = sha256()
    history, readings = [], Counter()
    started = perf_counter()

    def record(step):
        result = baseline.evaluate(runtime, norm, model, data)
        prior.persist(dest / f"step_{step:03}.json", result)
        row = dict(step=step, **{name: {k:v for k,v in items.items() if k!="cases"}
                               for name,items in result.items()})
        history.append(row)
        print(seed, step, [row[key]["both"]["support"] for key in ("fixed_train","fixed_val")],
              [row[key]["both"]["strict"] for key in ("fixed_train","fixed_val")], flush=True)

    record(0)
    stream = zip(baseline.batches(pairs, seed), triplet_schedule(seed, baseline.STEPS), strict=True)
    for step, (ids,triplet) in enumerate(stream, 1):
        pose_schedule.update(ids.numpy().tobytes())
        view_schedule.update(bytes(triplet))
        readings[triplet] += 1
        raw = model.emit(view_key(triplet), ids)
        loss = train_loss(runtime, norm, model, ids, raw, training[triplet], fixed, contact)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step in baseline.EVAL_STEPS:
            record(step)
    counts = {",".join(map(str, k)): v for k,v in sorted(readings.items())}
    assert counts == locked["view_count"][str(seed)]
    assert pose_schedule.hexdigest() == reference[seed]["schedule_sha256"]
    final = dest / "final.pt"
    torch.save(model.head.state_dict(), final)
    prior.persist(receipt, dict(mode="multi", seed=seed, protocol_sha256=prior.digest(PROTOCOL),
                               schedule_sha256=pose_schedule.hexdigest(), view_schedule_sha256=view_schedule.hexdigest(),
                               view_count=counts, initial_sha256=initialization, source_sha256=parent["final_sha256"],
                               weight_sha256=prior.digest(final), elapsed_seconds=perf_counter()-started, history=history))


def finish():
    assert prior.read(PROTOCOL)["hashes"] == hashes()
    _, reference = fixed_reference()
    records = []
    for seed in prior.SEEDS:
        path = RESULTS / "multi" / f"seed_{seed}"
        row = prior.read(path / "run.json")
        fixed = reference[seed]
        assert row["mode"] == "multi" and row["seed"] == seed and row["protocol_sha256"] == prior.digest(PROTOCOL)
        assert all(row[k] == fixed[k] for k in ("source_sha256","initial_sha256","schedule_sha256"))
        assert row["history"][0] == fixed["history"][0]
        assert [x["step"] for x in row["history"]] == list(baseline.EVAL_STEPS)
        assert row["weight_sha256"] == prior.digest(path / "final.pt")
        records.append(row)
    prior.persist(RESULTS / "selection.json", dict(protocol_sha256=prior.digest(PROTOCOL), modes={"multi":records}))
    print("verified three equal-budget runs with identical pose batches and frozen control", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock","train","finish"))
    parser.add_argument("--seed", type=int, choices=prior.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "lock":
        lock()
    elif args.stage == "finish":
        finish()
    elif args.seed is not None:
        trial(args.seed)
    else:
        parser.error("--seed required for train")
