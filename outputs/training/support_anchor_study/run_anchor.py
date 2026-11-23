"""Train the matched control and absolute support-foot target with known cues."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from anchor_loss import HEIGHT_STUDY, absolute_pair_penalty
from training import (CONTACT_WEIGHT, INTERVAL, LEARNING_RATE, RESPONSE_WEIGHT, SEEDS, STEPS,
                      ContactViolations, Pilot, batches, digest, digest_state, engine, measures,
                      persist, prepare, read, reduce_violations, stats, train_loss, validation_rank)


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
PRIOR_PROTOCOL = HEIGHT_STUDY / "results/protocol.json"
PRIOR_SELECTION = HEIGHT_STUDY / "results/selection.json"


class AnchorPilot(Pilot):
    def swap_cost(self, batch, native, contact):
        midpoint = len(batch) // 2
        indices = torch.tensor([midpoint - 1, len(batch) - 1])
        original = batch[indices]
        target = original.flip(0)
        q, t = self.decode(self.emit("train", original, target))
        reference = self.refs["train"]
        right = self.right["train"][original[-1]].expand(len(original))
        movement = absolute_pair_penalty(self.skin(native[indices].detach()), self.pads(q, t),
                                         reference[original], reference[target], right)
        geometry = reduce_violations(contact(q, t, target), contact.active_mask(target), "mean")
        return RESPONSE_WEIGHT * movement + CONTACT_WEIGHT * geometry


MODES = {"control": Pilot, "anchor": AnchorPilot}


def hashes():
    prior = read(PRIOR_PROTOCOL)
    assert all(digest(HERE.parent / path) == expected for path, expected in prior["hashes"].items())
    assert read(PRIOR_SELECTION)["protocol_sha256"] == digest(PRIOR_PROTOCOL)
    paths = [HERE / name for name in ("plan.md", "run_anchor.py", "anchor_loss.py")]
    paths.extend((PRIOR_PROTOCOL, PRIOR_SELECTION))
    return {p.relative_to(HERE.parent).as_posix(): digest(p) for p in paths}


def lock():
    if PROTOCOL.exists():
        assert read(PROTOCOL)["hashes"] == hashes()
        return
    runtime, source, norm, _ = engine()
    data, pairs = prepare(runtime)
    prior = read(PRIOR_PROTOCOL)
    assert prior["sampling"] == {k: len(v) for k, v in pairs.items()}
    assert prior["rows"] == {name: [x["row"]["id"] for x in subset.items] for name, subset in data.items()}
    assert prior["steps"] == STEPS and prior["seeds"] == list(SEEDS)
    assert prior["lr"] == LEARNING_RATE
    check = {}
    models = [cls(runtime, source, norm, data, SEEDS[0], "C") for cls in MODES.values()]
    torch.testing.assert_close(models[0].emit("train"), models[1].emit("train"), atol=0., rtol=0.)
    assert digest_state(models[0].head) == digest_state(models[1].head)
    for key, split in (("role_train", "train"), ("role_val", "role_val")):
        a, b = pairs[key].unbind(1)
        fixed = (1 - models[1].right[split][b].long())[:, None]
        assert all(models[1].support[split][ids].gather(1, fixed).bool().all() for ids in (a, b))
    contact = ContactViolations(runtime.body, data["train"])
    idx = next(iter(batches(pairs, SEEDS[0])))
    for mode, pilot in zip(MODES, models, strict=True):
        raw = pilot.emit("train", idx)
        swapped = pilot.swap_cost(idx, raw, contact)
        loss = train_loss(runtime, norm, data["train"], idx, raw) + swapped
        grads = torch.autograd.grad(loss, tuple(pilot.head.parameters()))
        assert torch.isfinite(loss) and all(torch.isfinite(tensor).all() for tensor in grads)
        check[mode] = {"first_loss": float(loss.detach()), "first_swap_loss": float(swapped.detach()),
                       "gradient_norm": float(torch.linalg.vector_norm(torch.cat([g.flatten() for g in grads])))}
        assert check[mode]["gradient_norm"] > 0.
    record = dict(hashes=hashes(), modes=list(MODES), steps=STEPS, seeds=list(SEEDS), interval=INTERVAL,
                  lr=LEARNING_RATE, source_rows=prior["rows"], sampling=prior["sampling"],
                  mode_checks=check, initial_sha256=digest_state(models[0].head))
    RESULTS.mkdir(exist_ok=True)
    persist(PROTOCOL, record)
    print("locked", digest(PROTOCOL), check, flush=True)


def trial(runtime, source, norm, data, pairs, seed, mode):
    model = MODES[mode](runtime, source, norm, data, seed, "C")
    head = model.head
    initial = digest_state(head)
    dest = RESULTS / mode / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "run.json"
    if receipt.exists():
        info = read(receipt)
        assert info["protocol_sha256"] == digest(PROTOCOL) and info["initial_sha256"] == initial
        assert digest(dest / "selected.pt") == info["selected"]["sha256"]
        assert digest(dest / "final.pt") == info["final_sha256"]
        return
    contact = ContactViolations(runtime.body, data["train"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=.004)
    schedule = sha256()
    history = []
    best = None
    started = perf_counter()
    for step, idx in enumerate(batches(pairs, seed), 1):
        schedule.update(idx.numpy().tobytes())
        raw = model.emit("train", idx)
        loss = train_loss(runtime, norm, data["train"], idx, raw) + model.swap_cost(idx, raw, contact)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % INTERVAL:
            continue
        full = measures(runtime, norm, model, data, pairs)
        entry = dict(step=step, train=stats(full["fixed_train"]), val=stats(full["fixed_val"]),
                     role=full["role_val"]["summary"], response=full["response"])
        entry["rank"] = validation_rank(entry["val"])
        history.append(entry)
        if best is None or entry["rank"] < best["rank"]:
            best = entry.copy()
            torch.save(head.state_dict(), dest / "selected.pt")
            persist(dest / "selected.json", full)
        if step == STEPS:
            torch.save(head.state_dict(), dest / "final.pt")
            persist(dest / "final.json", full)
        print(mode, seed, step, "val", entry["val"], "response", entry["response"]["passes_with_fixed"], flush=True)
    chosen = dest / "selected.pt"
    best.update(path=chosen.relative_to(HERE).as_posix(), sha256=digest(chosen))
    persist(receipt, dict(seed=seed, mode=mode, selected=best, history=history,
                         protocol_sha256=digest(PROTOCOL), parent_sha256=model.parent_sha,
                         initial_sha256=initial, schedule_sha256=schedule.hexdigest(),
                         final_sha256=digest(dest / "final.pt"), elapsed_seconds=perf_counter() - started))


def finish():
    assert read(PROTOCOL)["hashes"] == hashes()
    old = read(PRIOR_SELECTION)["modes"]["C"]
    all_runs = {mode: [] for mode in MODES}
    for prior, seed in zip(old, SEEDS, strict=True):
        for mode in MODES:
            dest = RESULTS / mode / f"seed_{seed}"
            run = read(dest / "run.json")
            assert run["mode"] == mode and run["seed"] == seed
            assert run["protocol_sha256"] == digest(PROTOCOL)
            for field in ("parent_sha256", "initial_sha256", "schedule_sha256"):
                assert run[field] == prior[field]
            history = run["history"]
            assert [x["step"] for x in history] == [120, 240, 360]
            assert all(run["selected"][k] == v for k, v in min(history, key=lambda e: e["rank"]).items())
            assert digest(HERE / run["selected"]["path"]) == run["selected"]["sha256"]
            assert digest(dest / "final.pt") == run["final_sha256"]
            if mode == "control":
                assert history == prior["history"], f"Old C did not reproduce at seed {seed}"
                for filename in ("selected.json", "final.json"):
                    original = HEIGHT_STUDY / "results/C" / f"seed_{seed}" / filename
                    assert digest(dest / filename) == digest(original)
            all_runs[mode].append(run)
    persist(RESULTS / "selection.json", dict(protocol_sha256=digest(PROTOCOL), modes=all_runs))
    print("Verified six matched receipts; control reproduces all prior output records.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "train", "finish"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "lock":
        lock()
    elif args.stage == "finish":
        finish()
    elif args.seed is not None:
        assert read(PROTOCOL)["hashes"] == hashes()
        runtime, source, norm, _ = engine()
        data, pairs = prepare(runtime)
        for mode in MODES:
            trial(runtime, source, norm, data, pairs, args.seed, mode)
    else:
        parser.error("--seed is required for train")


if __name__ == "__main__":
    main()
