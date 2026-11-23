"""Fit the same bilateral training examples with and without direct contact supervision."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.with_name("normal_coupled_study")
ANCHOR = HERE.with_name("support_anchor_study")
RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
OLD = PARENT / "results"
STEPS = 240
EVAL_STEPS = (0, 60, 120, STEPS)
LEARNING_RATE = .00035
MODES = ("ordinary", "contact")
sys.path[:0] = [str(PARENT), str(ANCHOR)]

from run_coupled import extra_losses, prior
from bar_metrics import joint_ok, physical
from check_output import normal_checks
from bilateral_contact import BilateralContact


def source():
    protocol = prior.read(OLD / "protocol.json")
    assert all(prior.digest(HERE.parent / path) == stamp for path, stamp in protocol["hashes"].items())
    selected = prior.read(OLD / "selection.json")
    assert selected["protocol_sha256"] == prior.digest(OLD / "protocol.json")
    return protocol, {r["seed"]: r for r in selected["modes"]["coupled"]}


def hashes():
    sources = [OLD / name for name in ("protocol.json", "selection.json", "evaluation.json")]
    sources += [HERE / n for n in ("plan.md", "run_fit.py", "bilateral_contact.py")]
    sources += [ANCHOR / "check_output.py"]
    return {f.relative_to(HERE.parent).as_posix(): prior.digest(f) for f in sources}


def setup():
    runtime, source_weights, norm, _ = prior.engine()
    data, pairs = prior.prepare(runtime)
    ordered = torch.cat((pairs["near"], pairs["far"]))
    train = data["train"]
    known_both = {item["row"]["id"] for item in data["fixed_train"].items
                  if set(data["fixed_train"].support[item["row"]["id"]]) == {"left", "right"}}
    both = torch.tensor([item["row"]["id"] in known_both for item in train.items])
    selected = ordered[both[ordered].all(dim=1)]
    assert selected.shape == (8, 2) and len(known_both) == 16
    assert selected.flatten().unique().equal(both.nonzero().flatten())
    ref = prior.read(prior.PROTOCOL)["rows"]
    assert ref == {name: [item["row"]["id"] for item in d.items] for name, d in data.items()}
    for i, item in enumerate(data["fixed_train"].items):
        ident = item["row"]["id"]
        other = ref["train"].index(ident)
        assert torch.equal(data["fixed_train"].tokens[i], train.tokens[other])
    return runtime, source_weights, norm, data, selected


def start(runtime, source_weights, norm, data, seed, receipt):
    model = prior.Pilot(runtime, source_weights, norm, data, seed, "C")
    assert model.parent_sha == receipt["parent_sha256"]
    checkpoint = OLD / "coupled" / f"seed_{seed}" / "final.pt"
    assert receipt["history"][-1]["step"] == 360
    assert receipt["final_sha256"] == prior.digest(checkpoint)
    model.head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    original = prior.read(checkpoint.with_suffix(".json"))
    for k in ("fixed_train", "fixed_val"):
        raw = model.emit(k)
        torch.testing.assert_close(raw, raw.new_tensor([r["raw_69"] for r in original[k]["cases"]]),
                                   atol=0., rtol=0.)
    return model


def batches(selected, seed):
    rng = torch.Generator().manual_seed(seed + 517330)
    for _ in range(STEPS):
        pairs = selected[torch.randint(len(selected), (4,), generator=rng)]
        yield pairs.T.flatten()


def ordinary_loss(runtime, norm, model, ids, raw, weights):
    old = prior.train_loss(runtime, norm, model.data["train"], ids, raw)
    extra = extra_losses(runtime, model, ids, raw, include_root=True)
    return old + sum(weights[k] * val for k, val in extra.items())


def strata(report, normal, data, label):
    pairs = [(row, check) for row, check in zip(report["cases"], normal["cases"], strict=True)
             if len(data.support[row["id"]]) == label]
    rows = [r for r, _ in pairs]
    projection = {}
    for name in ("shoulder", "wrist", "knee"):
        observations = [check["projection"][name] for _, check in pairs]
        n = sum(x["count"] for x in observations)
        projection[name] = sum(x["mean"] * x["count"] for x in observations if x["count"]) / n
    return dict(total=len(rows), names=[r["id"] for r in rows], support=sum(r["planted"] for r in rows),
                physical=sum(physical(r) for r in rows), strict=sum(joint_ok(r) for r in rows),
                action=sum(r["metrics"]["good"] for r in rows), seat=sum(r["seat_supported"] for r in rows),
                bar=sum(r["crossbar_collision"] for r in rows), floor=sum(r["floor_hit"] > .1 for r in rows),
                deep_floor=sum(r["floor_hit"] > 5. for r in rows), projection_px=projection)


@torch.no_grad()
def evaluate(runtime, norm, model, data):
    info = {}
    for split in ("fixed_train", "fixed_val"):
        dataset = data[split]
        report = prior.evaluate(runtime, norm, dataset, model.emit(split))
        normal = normal_checks(runtime, norm, model, dataset, report)
        info[split] = dict(both=strata(report, normal, dataset, 2), single=strata(report, normal, dataset, 1),
                           cases=report["cases"])
        assert info[split]["both"]["total"] == 16 and info[split]["single"]["total"] == 8
    return info


def lock():
    if PROTOCOL.exists():
        assert prior.read(PROTOCOL)["hashes"] == hashes()
        return
    protocol, originals = source()
    weights = protocol["loss_weights"]
    runtime, source_weights, norm, data, selected = setup()
    for split in ("fixed_train", "fixed_val"):
        dataset = data[split]
        gt = (prior.pack_pose(dataset.q, dataset.t) - norm["mean"]) / norm["scale"]
        check = prior.evaluate(runtime, norm, dataset, gt)
        assert all(joint_ok(r) for r in check["cases"])
    prior_rows = prior.read(prior.PROTOCOL)["rows"]
    labels = {split: {"both": [x["row"]["id"] for x in data[split].items if len(data[split].support[x["row"]["id"]])==2]}
              for split in ("fixed_train","fixed_val")}
    calibration = []
    contact = BilateralContact(runtime.body, data["train"])
    for seed in prior.SEEDS:
        model = start(runtime, source_weights, norm, data, seed, originals[seed])
        stream = iter(batches(selected, seed))
        for step in range(4):
            ids = next(stream)
            raw = model.emit("train", ids).detach().requires_grad_()
            ordinary = ordinary_loss(runtime, norm, model, ids, raw, weights)
            additional = contact(*model.decode(raw), ids)
            a, = torch.autograd.grad(ordinary, raw, retain_graph=True)
            b, = torch.autograd.grad(additional, raw)
            norms = [float(g.index_select(1, model.indices).norm()) for g in (a,b)]
            assert all(torch.isfinite(g).all() for g in (a,b))
            calibration.append(dict(seed=seed, step=step+1, ordinary=norms[0], contact=norms[1]))
    ratios = [row["ordinary"]/row["contact"] for row in calibration if row["contact"] > 0.]
    assert ratios and median(ratios) > 0.
    weight = median(ratios)
    RESULTS.mkdir(exist_ok=True)
    prior.persist(PROTOCOL, dict(hashes=hashes(), modes=MODES, steps=STEPS, seeds=prior.SEEDS,
                  lr=LEARNING_RATE, evaluation_steps=EVAL_STEPS, rows=prior_rows, labels=labels,
                  source_weights={str(seed): run["final_sha256"] for seed,run in originals.items()},
                  selected_pairs=[[prior_rows["train"][int(i)] for i in pair] for pair in selected],
                  ordinary_weights=weights, contact_weight=weight, calibration=calibration))
    print("locked", prior.digest(PROTOCOL), "contact weight", weight, "calibration count", len(ratios), flush=True)


def trial(runtime, source_weights, norm, data, pairs, receipt, seed, mode, locked):
    model = start(runtime, source_weights, norm, data, seed, receipt)
    dest = RESULTS / mode / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    result = dest / "run.json"
    if result.exists():
        archived = prior.read(result)
        assert archived["protocol_sha256"] == prior.digest(PROTOCOL)
        assert archived["weight_sha256"] == prior.digest(dest / "final.pt")
        return
    original_digest = prior.digest_state(model.head)
    contact = BilateralContact(runtime.body, data["train"]) if mode == "contact" else None
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=LEARNING_RATE, weight_decay=.004)
    schedule = sha256()
    history = []
    started = perf_counter()

    def evaluate_step(step):
        full = evaluate(runtime, norm, model, data)
        prior.persist(dest / f"step_{step:03}.json", full)
        entry = dict(step=step, **{split: {k:v for k,v in summary.items() if k!="cases"}
                                  for split, summary in full.items()})
        history.append(entry)
        print(mode, seed, step,
              [entry[k]["both"]["support"] for k in ("fixed_train","fixed_val")],
              [entry[k]["both"]["strict"] for k in ("fixed_train","fixed_val")], flush=True)

    evaluate_step(0)
    for step, ids in enumerate(batches(pairs, seed), 1):
        schedule.update(ids.numpy().tobytes())
        raw = model.emit("train", ids)
        loss = ordinary_loss(runtime, norm, model, ids, raw, locked["ordinary_weights"])
        if contact is not None:
            loss = loss + locked["contact_weight"] * contact(*model.decode(raw), ids)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step in EVAL_STEPS:
            evaluate_step(step)
    checkpoint = dest / "final.pt"
    torch.save(model.head.state_dict(), checkpoint)
    prior.persist(result, dict(seed=seed, mode=mode, protocol_sha256=prior.digest(PROTOCOL),
                               initial_sha256=original_digest, source_sha256=receipt["final_sha256"],
                               schedule_sha256=schedule.hexdigest(), weight_sha256=prior.digest(checkpoint),
                               elapsed_seconds=perf_counter()-started, history=history))


def finish():
    locked = prior.read(PROTOCOL)
    assert locked["hashes"] == hashes()
    runs = {mode: [] for mode in MODES}
    for seed in prior.SEEDS:
        matched = [prior.read(RESULTS / mode / f"seed_{seed}/run.json") for mode in MODES]
        assert all(matched[0][field] == matched[1][field] for field in (
                   "initial_sha256", "source_sha256", "schedule_sha256", "protocol_sha256"))
        assert matched[0]["history"][0] == matched[1]["history"][0]
        for mode, run in zip(MODES, matched, strict=True):
            assert run["seed"] == seed and run["mode"] == mode
            assert run["source_sha256"] == locked["source_weights"][str(seed)]
            assert run["protocol_sha256"] == prior.digest(PROTOCOL)
            assert [x["step"] for x in run["history"]] == list(EVAL_STEPS)
            assert prior.digest(RESULTS / mode / f"seed_{seed}/final.pt") == run["weight_sha256"]
            runs[mode].append(run)
    prior.persist(RESULTS / "selection.json", dict(protocol_sha256=prior.digest(PROTOCOL), modes=runs))
    print("verified six runs and six weight hashes, primary readout at fixed step", STEPS, flush=True)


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
        locked = prior.read(PROTOCOL)
        assert locked["hashes"] == hashes()
        _, receipts = source()
        setup_args = setup()
        for mode in MODES:
            trial(*setup_args, receipts[args.seed], args.seed, mode, locked)
    else:
        parser.error("--seed required for train")
