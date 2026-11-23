"""Isolate an added support-pad height loss under the sealed height protocol."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
ANCHOR = HERE.with_name("support_anchor_study")
HEIGHT = HERE.with_name("support_height_study")
sys.path.insert(0, str(HEIGHT))

import training as prior
from vertical_loss import support_height_loss


class VerticalPilot(prior.Pilot):
    def swap_cost(self, batch, native, contact):
        midpoint = len(batch) // 2
        indices = torch.tensor([midpoint - 1, len(batch) - 1])
        source = batch[indices]
        target = source.flip(0)
        q, t = self.decode(self.emit("train", source, target))
        predicted = self.pads(q, t)
        unchanged = self.skin(native[indices].detach())
        reference = self.refs["train"]
        right = self.right["train"][source[-1]].expand(len(source))
        movement = prior.pair_penalty(unchanged, predicted, reference[source], reference[target], right)
        landing = support_height_loss(predicted, reference[target], right)
        geometry = prior.reduce_violations(contact(q, t, target), contact.active_mask(target), "mean")
        return prior.RESPONSE_WEIGHT * movement + prior.CONTACT_WEIGHT * geometry + prior.RESPONSE_WEIGHT * landing


def hashes():
    assert prior.read(prior.PROTOCOL)["hashes"] == prior.manifest()
    paths = [prior.PROTOCOL, prior.RESULTS / "selection.json"]
    paths += [ANCHOR / "results" / name for name in ("protocol.json", "selection.json", "evaluation.json")]
    paths += [HERE / name for name in ("plan.md", "run_vertical.py", "vertical_loss.py")]
    return {p.relative_to(HERE.parent).as_posix(): prior.digest(p) for p in paths}


def lock():
    if PROTOCOL.exists():
        assert prior.read(PROTOCOL)["hashes"] == hashes()
        return
    runtime, source, norm, _ = prior.engine()
    data, pairs = prior.prepare(runtime)
    archived = prior.read(prior.PROTOCOL)
    assert archived["rows"] == {split: [x["row"]["id"] for x in subset.items] for split, subset in data.items()}
    model = VerticalPilot(runtime, source, norm, data, prior.SEEDS[0], "C")
    control = prior.Pilot(runtime, source, norm, data, prior.SEEDS[0], "C")
    assert prior.digest_state(model.head) == prior.digest_state(control.head)
    for key, split in (("role_train", "train"), ("role_val", "role_val")):
        base, raised = pairs[key].unbind(1)
        foot = (1 - model.right[split][raised].long())[:, None]
        assert all(model.support[split][ids].gather(1, foot).bool().all() for ids in (base, raised))
    idx = next(iter(prior.batches(pairs, prior.SEEDS[0])))
    contact = prior.ContactViolations(runtime.body, data["train"])
    produced = model.emit("train", idx)
    torch.testing.assert_close(produced, control.emit("train", idx), rtol=0., atol=0.)
    old_cost = control.swap_cost(idx, produced, contact).detach()
    new_cost = model.swap_cost(idx, produced, contact)
    assert 0. < old_cost < new_cost
    loss = prior.train_loss(runtime, norm, data["train"], idx, produced) + new_cost
    grad = torch.cat([x.flatten() for x in torch.autograd.grad(loss, tuple(model.head.parameters()))])
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.norm() > 0
    record = dict(hashes=hashes(), steps=prior.STEPS, seeds=prior.SEEDS, interval=prior.INTERVAL,
                  lr=prior.LEARNING_RATE, rows=archived["rows"], sampling=archived["sampling"],
                  initial_swap={"original": float(old_cost), "vertical": float(new_cost.detach()),
                                "gradient_norm": float(grad.norm())})
    RESULTS.mkdir(exist_ok=True)
    prior.persist(PROTOCOL, record)
    print("locked", prior.digest(PROTOCOL), record["initial_swap"], flush=True)


def train(seed):
    assert prior.read(PROTOCOL)["hashes"] == hashes()
    runtime, source, norm, _ = prior.engine()
    data, pairs = prior.prepare(runtime)
    model = VerticalPilot(runtime, source, norm, data, seed, "C")
    head = model.head
    initial = prior.digest_state(head)
    dest = RESULTS / "vertical" / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "run.json"
    if receipt.exists():
        existing = prior.read(receipt)
        assert existing["protocol_sha256"] == prior.digest(PROTOCOL) and existing["initial_sha256"] == initial
        return
    contact = prior.ContactViolations(runtime.body, data["train"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=prior.LEARNING_RATE, weight_decay=.004)
    schedule = sha256()
    history = []
    best = None
    started = perf_counter()
    for step, idx in enumerate(prior.batches(pairs, seed), 1):
        schedule.update(idx.numpy().tobytes())
        raw = model.emit("train", idx)
        loss = prior.train_loss(runtime, norm, data["train"], idx, raw) + model.swap_cost(idx, raw, contact)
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
        print(seed, step, entry["val"], "stable response", entry["response"]["passes_with_fixed"], flush=True)
    selected = dest / "selected.pt"
    best.update(path=selected.relative_to(HERE).as_posix(), sha256=prior.digest(selected))
    prior.persist(receipt, dict(seed=seed, mode="vertical", selected=best, history=history,
                               protocol_sha256=prior.digest(PROTOCOL), parent_sha256=model.parent_sha,
                               initial_sha256=initial, schedule_sha256=schedule.hexdigest(),
                               final_sha256=prior.digest(dest / "final.pt"), elapsed_seconds=perf_counter() - started))


def finish():
    assert prior.read(PROTOCOL)["hashes"] == hashes()
    old = prior.read(ANCHOR / "results/selection.json")["modes"]["control"]
    selected = []
    for c, seed in zip(old, prior.SEEDS, strict=True):
        dest = RESULTS / "vertical" / f"seed_{seed}"
        run = prior.read(dest / "run.json")
        assert run["mode"] == "vertical" and run["seed"] == seed
        assert run["protocol_sha256"] == prior.digest(PROTOCOL)
        assert all(run[key] == c[key] for key in ("parent_sha256", "initial_sha256", "schedule_sha256"))
        assert [row["step"] for row in run["history"]] == [120, 240, 360]
        assert all(run["selected"][k] == v for k, v in min(run["history"], key=lambda x: x["rank"]).items())
        assert run["selected"]["sha256"] == prior.digest(HERE / run["selected"]["path"])
        assert run["final_sha256"] == prior.digest(dest / "final.pt")
        selected.append(run)
    prior.persist(RESULTS / "selection.json",
                  dict(protocol_sha256=prior.digest(PROTOCOL), modes={"vertical": selected}))
    print("verified three matched runs, selection ranks and six checkpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "train", "finish"))
    parser.add_argument("--seed", type=int, choices=prior.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "lock":
        lock()
    elif args.stage == "finish":
        finish()
    elif args.seed is not None:
        train(args.seed)
    else:
        parser.error("--seed is required for train")
