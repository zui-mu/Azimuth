"""Run the matched support-and-crossbar training pilot on a sealed cohort."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.with_name("crossbar_diagnostic_study")
sys.path.insert(0, str(DIAGNOSTIC))

from run_diagnostics import (
    INTERVAL, LEARNING_RATE, LOCK, SEEDS, STEPS, digest_state, engine, evaluate,
    freeze_features, load_sets, make_geometry_probe, persist, step_batches, train_loss,
    visualize_metrics,
)
from direct_model import decode, digest, read


RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
PREFLIGHT = RESULTS / "preflight.json"
MODES = {"A": None, "B": "mean", "C": "worst"}
MIN_SEED_PASSES = 2


def stats(report):
    return dict(visualize_metrics(report), floor_gt_5=sum(row["floor_hit"] > 5. for row in report["cases"]))


def validation_rank(row):
    return [-row["joint"], -row["pair_joint"], -row["physical"], -row["action"], row["floor_gt_5"],
            -row["pair_physical"], row["bar"], row["paired_mm"]]


def expansion_result(control, treatment):
    cases = []
    for a, b in zip(control, treatment, strict=True):
        change = {key: b[key] - a[key] for key in ("pair_joint", "physical", "action", "floor_gt_5")}
        qualifies = (change["pair_joint"] >= 2 and change["physical"] >= 0 and
                     change["action"] >= 0 and change["floor_gt_5"] <= 0)
        cases.append(dict(change=change, qualifies=qualifies))
    count = sum(row["qualifies"] for row in cases)
    return {"qualifying_seeds": count, "pass": count >= MIN_SEED_PASSES, "by_seed": cases}


def preflight_hashes():
    return {
        str(path.relative_to(HERE.parent)): digest(path)
        for path in (LOCK, DIAGNOSTIC / "run_diagnostics.py", DIAGNOSTIC / "geometry_probe.py",
                     HERE / "plan.md", HERE / "joint_loss.py", HERE / "run_joint.py", PREFLIGHT)
    }


def model_at_start(runtime, source, norm, seed):
    torch.manual_seed(seed)
    return make_geometry_probe(runtime, source, norm, seed, "base")


def contact_cost(contact, norm, data, ids, raw, reduction):
    from joint_loss import reduce_violations
    tokens = data.tokens[ids]
    pose, translation, _ = decode(lambda _: raw, tokens, norm)
    return reduce_violations(contact(pose, translation, ids), contact.active_mask(ids), reduction)


def calibrate():
    from joint_loss import ContactViolations
    assert not PROTOCOL.exists()
    assert read(PREFLIGHT)["pass"]
    runtime, source, norm, _ = engine()
    train = load_sets(runtime)["train"]
    contact = ContactViolations(runtime.body, train)
    gradients = []
    starts = {}
    for seed in SEEDS:
        model, parent_hash = model_at_start(runtime, source, norm, seed)
        starts[str(seed)] = dict(parent_sha256=parent_hash, initial_sha256=digest_state(model.head))
        base, _ = freeze_features(model, train)
        for ids in step_batches(len(train.items), 8, seed, 6):
            raw = base[ids].clone().requires_grad_()
            old = train_loss(runtime, norm, train, ids, raw)
            fresh = contact_cost(contact, norm, train, ids, raw, "mean")
            idx = model.previous.indices
            g_old = torch.autograd.grad(old, raw)[0][:, idx].norm().item()
            g_fresh = torch.autograd.grad(fresh, raw)[0][:, idx].norm().item()
            gradients.append(dict(seed=seed, indices=ids.tolist(), old=g_old, new=g_fresh))
    old_g = torch.tensor([row["old"] for row in gradients]).median().item()
    new_g = torch.tensor([row["new"] for row in gradients]).median().item()
    assert new_g > 0 and torch.isfinite(torch.tensor([old_g, new_g])).all()
    coefficient = max(.05, min(.50, .5 * old_g / new_g))
    record = dict(cohort_sha256=digest(LOCK), hashes=preflight_hashes(), coefficient=coefficient,
                  median_old_gradient=old_g, median_new_gradient=new_g, batches=gradients,
                  starts=starts, steps=STEPS, interval=INTERVAL, learning_rate=LEARNING_RATE,
                  seeds=SEEDS, modes=MODES)
    RESULTS.mkdir(exist_ok=True)
    persist(PROTOCOL, record)
    print("protocol locked", digest(PROTOCOL), "coefficient", coefficient, "median gradients", old_g, new_g,
          flush=True)


def verify_protocol():
    protocol = read(PROTOCOL)
    assert protocol["hashes"] == preflight_hashes()
    assert protocol["steps"] == STEPS and protocol["interval"] == INTERVAL
    return protocol


def save_state(path, model):
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def trial(runtime, source, norm, data, contact, protocol, seed, mode):
    model, parent_hash = model_at_start(runtime, source, norm, seed)
    initial_hash = digest_state(model.head)
    assert protocol["starts"][str(seed)] == dict(parent_sha256=parent_hash, initial_sha256=initial_hash)
    cached = {split: freeze_features(model, examples) for split, examples in data.items()}
    folder = RESULTS / mode / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "run.json"
    if result_path.exists():
        saved = read(result_path)
        assert saved["protocol_sha256"] == digest(PROTOCOL) and saved["initial_sha256"] == initial_hash
        assert digest(HERE / saved["selected"]["path"]) == saved["selected"]["sha256"]
        assert digest(HERE / saved["final_path"]) == saved["final_sha256"]
        return saved

    def predict(split, indices=None):
        base, features = cached[split]
        if indices is not None:
            base, features = base[indices], features[indices]
        return model.predict_from_features(base, features)

    with torch.no_grad():
        torch.testing.assert_close(predict("train"), cached["train"][0], atol=0., rtol=0.)

    train = data["train"]
    reduction = MODES[mode]
    opt = torch.optim.AdamW(model.head.parameters(), lr=LEARNING_RATE, weight_decay=.004)
    history = []
    running = defaultdict(float)
    batch_digest = sha256()
    selected = None
    started = perf_counter()
    for step, ids in enumerate(step_batches(len(train.items), 8, seed, STEPS), 1):
        batch_digest.update(ids.numpy().tobytes())
        raw = predict("train", ids)
        loss = train_loss(runtime, norm, train, ids, raw)
        extra = raw.new_zeros(()) if reduction is None else contact_cost(contact, norm, train, ids, raw, reduction)
        objective = loss + protocol["coefficient"] * extra
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        running["old"] += float(loss.detach())
        running["added_unweighted"] += float(extra.detach())
        running["total"] += float(objective.detach())
        if step % INTERVAL:
            continue
        model.eval()
        with torch.no_grad():
            metrics = {split: evaluate(runtime, norm, examples, predict(split)) for split, examples in data.items()}
        entry = dict(step=step, mean_loss={k: val / INTERVAL for k, val in running.items()},
                     **{split: stats(report) for split, report in metrics.items()})
        entry["rank"] = validation_rank(entry["val"])
        history.append(entry)
        running.clear()
        if selected is None or entry["rank"] < selected["rank"]:
            selected = entry.copy()
            save_state(folder / "selected.pt", model.head)
            persist(folder / "selected.json", metrics)
        if step == STEPS:
            save_state(folder / "final.pt", model.head)
            persist(folder / "final.json", metrics)
        print(mode, seed, step, "train", entry["train"], "val", entry["val"], flush=True)
        model.train()

    selected["path"] = (folder / "selected.pt").relative_to(HERE).as_posix()
    selected["sha256"] = digest(HERE / selected["path"])
    record = dict(mode=mode, seed=seed, parent_sha256=parent_hash, initial_sha256=initial_hash,
                  schedule_sha256=batch_digest.hexdigest(), cohort_sha256=digest(LOCK),
                  protocol_sha256=digest(PROTOCOL), selected=selected, history=history,
                  final_path=(folder / "final.pt").relative_to(HERE).as_posix(),
                  final_sha256=digest(folder / "final.pt"), elapsed_seconds=perf_counter() - started)
    persist(result_path, record)
    return record


def select():
    verify_protocol()
    trials = {mode: [read(RESULTS / mode / f"seed_{seed}" / "run.json") for seed in SEEDS] for mode in MODES}
    for seed, rows in zip(SEEDS, zip(*trials.values(), strict=True), strict=True):
        assert len({(row["seed"], row["initial_sha256"], row["schedule_sha256"], row["parent_sha256"])
                    for row in rows}) == 1 and rows[0]["seed"] == seed
        for row in rows:
            assert row["protocol_sha256"] == digest(PROTOCOL)
            assert row["cohort_sha256"] == digest(LOCK)
            assert digest(HERE / row["selected"]["path"]) == row["selected"]["sha256"]
            assert digest(HERE / row["final_path"]) == row["final_sha256"]
            assert [item["step"] for item in row["history"]] == [120, 240, 360]
    def selected_metrics(mode):
        return [row["selected"]["val"] for row in trials[mode]]

    def final_metrics(mode):
        return [row["history"][-1]["val"] for row in trials[mode]]

    gate = {
        mode: dict(selected=expansion_result(selected_metrics("A"), selected_metrics(mode)),
                   equal_steps=expansion_result(final_metrics("A"), final_metrics(mode)))
        for mode in ("B", "C")
    }
    result = dict(cohort_sha256=digest(LOCK), protocol_sha256=digest(PROTOCOL), modes=trials, expansion=gate,
                  qualifies=[mode for mode in gate if gate[mode]["selected"]["pass"]])
    persist(RESULTS / "selection.json", result)
    print("training selection locked", result["qualifies"], gate, flush=True)


def train(seed):
    from joint_loss import ContactViolations
    protocol = verify_protocol()
    runtime, source, norm, _ = engine()
    data = load_sets(runtime)
    contact = ContactViolations(runtime.body, data["train"])
    print("ready", seed, "pairs", len(data["train"].items) // 2, "coefficient", protocol["coefficient"], flush=True)
    for mode in MODES:
        trial(runtime, source, norm, data, contact, protocol, seed, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "train", "select"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "calibrate":
        calibrate()
    elif args.stage == "select":
        select()
    elif args.seed is not None:
        train(args.seed)
    else:
        parser.error("--seed required for training")
