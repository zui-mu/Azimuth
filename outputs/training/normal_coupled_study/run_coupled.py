"""Matched normal-view supervision for the frozen-encoder C pose head."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
HEIGHT = HERE.with_name("support_height_study")
ANCHOR = HERE.with_name("support_anchor_study")
DIAGNOSIS = HERE.with_name("normal_support_diagnostic")
RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
MODES = ("relative", "coupled")
sys.path.insert(0, str(HEIGHT))

import training as prior
from coupled_loss import relative_height_loss, root_anchor_loss


def extra_losses(runtime, model, ids, raw, include_root):
    dataset = model.data["train"]
    q, t = model.decode(raw)
    up = runtime.body.model_to_chair[2]
    pelvis = (t + runtime.body.rest_joints[0]) @ up
    ref_pelvis = (dataset.t[ids] + runtime.body.rest_joints[0]) @ up
    relative = relative_height_loss(model.pads(q, t), model.refs["train"][ids],
                                    pelvis, ref_pelvis, model.support["train"][ids].bool())
    losses = {"relative": relative}
    if include_root:
        losses["root"] = root_anchor_loss(q, dataset.q[ids], t, dataset.t[ids], runtime.body.model_to_chair)
    return losses


def hashes():
    assert prior.read(prior.PROTOCOL)["hashes"] == prior.manifest()
    receipt = ANCHOR / "results/selection.json"
    assert prior.read(receipt)["protocol_sha256"] == prior.digest(ANCHOR / "results/protocol.json")
    paths = [HERE / name for name in ("plan.md", "run_coupled.py", "coupled_loss.py")]
    paths.extend((prior.PROTOCOL, prior.RESULTS / "selection.json", receipt,
                  ANCHOR / "results/protocol.json", ANCHOR / "results/evaluation.json",
                  DIAGNOSIS / "root_rotation_replay.json", DIAGNOSIS / "oracle_replay.json"))
    return {path.relative_to(HERE.parent).as_posix(): prior.digest(path) for path in paths}


def calibrate(runtime, source, norm, data, pairs):
    rows = []
    for seed in prior.SEEDS:
        model = prior.Pilot(runtime, source, norm, data, seed, "C")
        stream = iter(prior.batches(pairs, seed))
        for i in range(4):
            ids = next(stream)
            raw = model.emit("train", ids).detach().requires_grad_()
            old = prior.train_loss(runtime, norm, data["train"], ids, raw)
            terms = dict(old=old, **extra_losses(runtime, model, ids, raw, include_root=True))
            norms = {}
            for name, term in terms.items():
                gradient, = torch.autograd.grad(term, raw, retain_graph=True)
                clipped = gradient.index_select(1, model.indices)
                assert torch.isfinite(clipped).all() and torch.isfinite(term)
                norms[name] = float(clipped.norm())
            assert all(magnitude > 0. for magnitude in norms.values())
            rows.append(dict(seed=seed, batch=i + 1, norm=norms))
    weights = {name: .25 * median(row["norm"]["old"] / row["norm"][name] for row in rows)
               for name in ("relative", "root")}
    return weights, rows


def lock():
    if PROTOCOL.exists():
        assert prior.read(PROTOCOL)["hashes"] == hashes()
        return
    runtime, source, norm, _ = prior.engine()
    data, pairs = prior.prepare(runtime)
    old = prior.read(prior.PROTOCOL)
    assert old["rows"] == {name: [x["row"]["id"] for x in d.items] for name, d in data.items()}
    assert old["sampling"] == {name: len(p) for name, p in pairs.items()}
    weights, observations = calibrate(runtime, source, norm, data, pairs)
    RESULTS.mkdir(exist_ok=True)
    record = dict(hashes=hashes(), modes=MODES, steps=prior.STEPS, seeds=prior.SEEDS,
                  interval=prior.INTERVAL, lr=prior.LEARNING_RATE, rows=old["rows"], sampling=old["sampling"],
                  loss_weights=weights, normal_gradients=observations)
    prior.persist(PROTOCOL, record)
    print("locked", prior.digest(PROTOCOL), weights, "calibration batches", len(observations), flush=True)


def trial(runtime, source, norm, data, pairs, seed, mode, weights):
    model = prior.Pilot(runtime, source, norm, data, seed, "C")
    head = model.head
    initial = prior.digest_state(head)
    dest = RESULTS / mode / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "run.json"
    if receipt.exists():
        existing = prior.read(receipt)
        assert existing["protocol_sha256"] == prior.digest(PROTOCOL) and existing["initial_sha256"] == initial
        assert prior.digest(dest / "selected.pt") == existing["selected"]["sha256"]
        assert prior.digest(dest / "final.pt") == existing["final_sha256"]
        return
    contact = prior.ContactViolations(runtime.body, data["train"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=prior.LEARNING_RATE, weight_decay=.004)
    schedule = sha256()
    history = []
    best = None
    started = perf_counter()
    for step, ids in enumerate(prior.batches(pairs, seed), 1):
        schedule.update(ids.numpy().tobytes())
        raw = model.emit("train", ids)
        old_loss = prior.train_loss(runtime, norm, data["train"], ids, raw) + model.swap_cost(ids, raw, contact)
        extra = extra_losses(runtime, model, ids, raw, include_root=mode == "coupled")
        loss = old_loss + sum(weights[key] * val for key, val in extra.items())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % prior.INTERVAL:
            continue
        full = prior.measures(runtime, norm, model, data, pairs)
        entry = dict(step=step, train=prior.stats(full["fixed_train"]), val=prior.stats(full["fixed_val"]),
                     role=full["role_val"]["summary"], response=full["response"])
        entry["rank"] = prior.validation_rank(entry["val"])
        history.append(entry)
        if best is None or entry["rank"] < best["rank"]:
            best = entry.copy()
            torch.save(head.state_dict(), dest / "selected.pt")
            prior.persist(dest / "selected.json", full)
        if step == prior.STEPS:
            torch.save(head.state_dict(), dest / "final.pt")
            prior.persist(dest / "final.json", full)
        print(mode, seed, step, entry["val"], "stable", entry["response"]["passes_with_fixed"], flush=True)
    selected = dest / "selected.pt"
    best.update(path=selected.relative_to(HERE).as_posix(), sha256=prior.digest(selected))
    prior.persist(receipt, dict(seed=seed, mode=mode, selected=best, history=history,
                               protocol_sha256=prior.digest(PROTOCOL), parent_sha256=model.parent_sha,
                               initial_sha256=initial, schedule_sha256=schedule.hexdigest(),
                               final_sha256=prior.digest(dest / "final.pt"), elapsed_seconds=perf_counter() - started))


def finish():
    assert prior.read(PROTOCOL)["hashes"] == hashes()
    controls = prior.read(ANCHOR / "results/selection.json")["modes"]["control"]
    modes = {name: [] for name in MODES}
    for control, seed in zip(controls, prior.SEEDS, strict=True):
        for group in MODES:
            folder = RESULTS / group / f"seed_{seed}"
            run = prior.read(folder / "run.json")
            assert run["seed"] == seed and run["mode"] == group and run["protocol_sha256"] == prior.digest(PROTOCOL)
            assert all(run[key] == control[key] for key in ("parent_sha256", "initial_sha256", "schedule_sha256"))
            assert [r["step"] for r in run["history"]] == [120, 240, 360]
            assert all(run["selected"][k] == v for k, v in min(run["history"], key=lambda r: r["rank"]).items())
            assert prior.digest(HERE / run["selected"]["path"]) == run["selected"]["sha256"]
            assert prior.digest(folder / "final.pt") == run["final_sha256"]
            modes[group].append(run)
    prior.persist(RESULTS / "selection.json", dict(protocol_sha256=prior.digest(PROTOCOL), modes=modes))
    print("verified six matched new runs at 360 steps and twelve checkpoint hashes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "train", "finish"))
    parser.add_argument("--seed", choices=prior.SEEDS, type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "lock":
        lock()
    elif args.stage == "finish":
        finish()
    elif args.seed is not None:
        locked = prior.read(PROTOCOL)
        assert locked["hashes"] == hashes()
        runtime, source, norm, _ = prior.engine()
        data, pairs = prior.prepare(runtime)
        for group in MODES:
            trial(runtime, source, norm, data, pairs, args.seed, group, locked["loss_weights"])
    else:
        parser.error("--seed required for train")
