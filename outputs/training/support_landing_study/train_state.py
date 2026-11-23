"""Train matched auxiliary and feedback versions after the landing diagnosis."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import torch

from diagnose_landing import HERE, DIAGNOSTIC, RESULTS
sys.path.insert(0, str(HERE.with_name("joint_contact_study")))
from run_joint import expansion_result, stats, validation_rank
from run_diagnostics import (INTERVAL, LEARNING_RATE, LOCK, SEEDS, STEPS, digest_state, engine, evaluate,
                             freeze_features, make_geometry_probe, persist, select_rows, train_loss)
from bar_data import CACHE, training_data
from bar_metrics import joint_ok, physical
from direct_model import decode, digest, read
from freedom import assess_single
from state_head import SupportStateHead, balanced_role_loss
import train_direct as core

MODES = ("A", "B", "C")
ROLE_WEIGHT = .20
ROLE_FILE = HERE / "role_pairs.json"
PROTOCOL = RESULTS / "training_protocol.json"


def labels(data):
    return torch.tensor([[side in data.support[item["row"]["id"]] for side in ("left", "right")]
                         for item in data.items], dtype=torch.bool)


def check_roles(rows, data):
    for pair in rows:
        first, second = [data.items[index]["row"] for index in pair["indices"]]
        assert [first["id"], second["id"]] == pair["ids"]
        assert first["family"] == second["family"] == pair["family"]
        assert first["furniture"] == second["furniture"]
        assert first["action"] == "base" and second["action"] in ("left", "right")
        assert second["action"] == pair["side"]
        assert set(data.support[first["id"]]) == {"left", "right"}
        assert set(data.support[second["id"]]) == {"left", "right"} - {pair["side"]}


def mapped_pairs(rows, by_original):
    return torch.tensor([[by_original[i] for i in p["indices"]] for p in rows])


def prepare(runtime):
    archive_train, archive_val = training_data(runtime)
    prior = read(LOCK)["split"]
    roles = read(ROLE_FILE)
    for split, archive in (("train", archive_train), ("val", archive_val)):
        check_roles(roles[split], archive)
    assert not (set(x["paired_family"] for x in roles["train"]) & set(x["paired_family"] for x in roles["val"]))
    assert len(roles["train"]) == 12 and 10 <= len(roles["val"]) <= 12
    all_train_ids = sorted(set(prior["train"]["indices"]) | {i for pair in roles["train"] for i in pair["indices"]})
    all_role_val_ids = sorted({i for pair in roles["val"] for i in pair["indices"]})
    data = {
        "train": select_rows(archive_train, dict(indices=all_train_ids, cameras=prior["train"]["cameras"])),
        "fixed_train": select_rows(archive_train, prior["train"]),
        "fixed_val": select_rows(archive_val, prior["val"]),
        "role_val": select_rows(archive_val, dict(indices=all_role_val_ids, cameras=prior["val"]["cameras"])),
    }
    train_lookup = {real: local for local, real in enumerate(all_train_ids)}
    val_lookup = {real: local for local, real in enumerate(all_role_val_ids)}
    pairs = {
        "near": mapped_pairs([x for x in prior["train"]["pairs"] if x["tag"] == "conflict"], train_lookup),
        "far": mapped_pairs([x for x in prior["train"]["pairs"] if x["tag"] == "far"], train_lookup),
        "role_train": mapped_pairs(roles["train"], train_lookup),
        "role_val": mapped_pairs(roles["val"], val_lookup),
    }
    return data, pairs


def batches(pairs, seed):
    random = torch.Generator().manual_seed(seed + 100719)
    for _ in range(STEPS):
        groups = [pairs[key][torch.randint(len(pairs[key]), (n,), generator=random)]
                  for key, n in (("near", 2), ("far", 1), ("role_train", 1))]
        yield torch.cat(groups).T.flatten()


def hashes():
    return {str(path.relative_to(HERE.parent)): digest(path) for path in (
        LOCK, CACHE, ROLE_FILE, RESULTS / "diagnosis.json", HERE / "state_head.py", HERE / "train_state.py",
        HERE / "plan.md", HERE / "training_plan.md", DIAGNOSTIC / "geometry_probe.py",
        DIAGNOSTIC / "run_diagnostics.py",
    )}


def lock_training():
    assert read(RESULTS / "diagnosis.json")["selected"] == "state"
    assert not PROTOCOL.exists()
    runtime, _, _, _ = engine()
    data, pairs = prepare(runtime)
    record = dict(hashes=hashes(), steps=STEPS, interval=INTERVAL, role_weight=ROLE_WEIGHT,
                  seeds=SEEDS, modes=MODES, pairs={key: value.tolist() for key, value in pairs.items()},
                  rows={key: [item["row"]["id"] for item in split.items] for key, split in data.items()})
    persist(PROTOCOL, record)
    print("locked", digest(PROTOCOL), {key: len(value) for key, value in pairs.items()}, flush=True)


@torch.no_grad()
def score_roles(runtime, norm, data, raw, logits, pairs, mode):
    rows = [assess_single(runtime, norm, data, i, value) for i, value in enumerate(raw)]
    supported = labels(data)
    pair_indices = pairs.tolist()
    summary = dict(pairs=len(pairs), cases=len(rows),
                   both_physical=sum(physical(rows[a]) and physical(rows[b]) for a, b in pair_indices),
                   both_joint=sum(joint_ok(rows[a]) and joint_ok(rows[b]) for a, b in pair_indices),
                   any_floor_gt5=sum(row["floor_hit"] > 5 for row in rows),
                   all_action=sum(row["metrics"]["good"] for row in rows))
    if mode != "A":
        probabilities = logits.sigmoid().cpu()
        decoded = probabilities >= .5
        accurate = (decoded == supported).all(dim=1)
        summary.update(states_exact=int(accurate.sum()), both_states_exact=int(accurate[pairs].all(dim=1).sum()),
                       base_states_exact=int(accurate[pairs[:, 0]].sum()),
                       lift_states_exact=int(accurate[pairs[:, 1]].sum()))
        for case, truth, cue in zip(rows, supported, probabilities, strict=True):
            case.update(expected_support=truth.tolist(), predicted_support=cue.tolist())
    return dict(summary=summary, cases=rows)


def train_one(runtime, source, norm, data, pairs, seed, mode):
    torch.manual_seed(seed)
    geometry, old_sha = make_geometry_probe(runtime, source, norm, seed, "base")
    cache = {key: freeze_features(geometry, split) for key, split in data.items()}
    old_head = geometry.head
    head = SupportStateHead(cache["train"][1].shape[1], old_head.normalizer.normalized_shape[0],
                            len(geometry.previous.indices), mode == "C")
    head.normalize.load_state_dict(old_head.normalizer.state_dict())
    head.encode[0].load_state_dict(old_head.predict[0].state_dict())
    head_sha = digest_state(head)
    train_labels = labels(data["train"])

    def predict(split, ids=None, override=None):
        base, features = cache[split]
        if ids is not None:
            base, features = base[ids], features[ids]
        offset, logits = head(features, override=override)
        return base.index_add(1, geometry.previous.indices, offset), logits

    with torch.no_grad():
        torch.testing.assert_close(predict("train")[0], cache["train"][0], atol=0., rtol=0.)
    folder = RESULTS / "training" / mode / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "run.json").is_file():
        record = read(folder / "run.json")
        assert record["protocol_sha256"] == digest(PROTOCOL)
        assert digest(HERE / record["selected"]["path"]) == record["selected"]["sha256"]
        return record
    opt = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=.004)
    schedule = sha256()
    history = []
    selected = None
    for step, ids in enumerate(batches(pairs, seed), 1):
        schedule.update(ids.numpy().tobytes())
        pred, logit = predict("train", ids)
        objective = train_loss(runtime, norm, data["train"], ids, pred)
        if mode != "A":
            objective = objective + ROLE_WEIGHT * balanced_role_loss(logit, train_labels[ids])
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if step % INTERVAL:
            continue
        with torch.no_grad():
            near = {name: evaluate(runtime, norm, data[name], predict(name)[0]) for name in ("fixed_train", "fixed_val")}
            raw, logits = predict("role_val")
            role = score_roles(runtime, norm, data["role_val"], raw, logits, pairs["role_val"], mode)
        entry = dict(step=step, train=stats(near["fixed_train"]), val=stats(near["fixed_val"]), role=role["summary"])
        entry["rank"] = validation_rank(entry["val"])
        history.append(entry)
        if selected is None or entry["rank"] < selected["rank"]:
            selected = entry.copy()
            torch.save(head.state_dict(), folder / "selected.pt")
            persist(folder / "selected.json", dict(**near, role_val=role))
        if step == STEPS:
            torch.save(head.state_dict(), folder / "final.pt")
            persist(folder / "final.json", dict(**near, role_val=role))
        print(seed, mode, step, entry["val"], entry["role"], flush=True)

    chosen_path = folder / "selected.pt"
    head.load_state_dict(torch.load(chosen_path, weights_only=True, map_location="cpu"))
    with torch.no_grad():
        a, b = pairs["role_val"].unbind(1)
        support = labels(data["role_val"])
        original, _ = predict("role_val", a, support[a])
        changed, _ = predict("role_val", a, support[b])
        true_joints = data["role_val"].joints
        native, translation, _ = decode(lambda _: original, data["role_val"].tokens[a], norm)
        mutated, new_translation, _ = decode(lambda _: changed, data["role_val"].tokens[a], norm)
        foot_ids = [7, 8, 10, 11]
        movement = (core.fk(runtime.body, mutated, new_translation) -
                    core.fk(runtime.body, native, translation))[:, foot_ids]
        target = (true_joints[b] - true_joints[a])[:, foot_ids]
        sensitivity = dict(mean_change_mm=float(movement.norm(dim=-1).mean() * 1000),
                           mean_error_mm=float((movement - target).norm(dim=-1).mean() * 1000),
                           mean_reference_mm=float(target.norm(dim=-1).mean() * 1000),
                           same_direction=int(((movement * target).sum(dim=(1, 2)) > 0).sum()))
    selected.update(path=chosen_path.relative_to(HERE).as_posix(), sha256=digest(chosen_path))
    record = dict(mode=mode, seed=seed, parent_sha256=old_sha, initial_sha256=head_sha,
                  protocol_sha256=digest(PROTOCOL), schedule_sha256=schedule.hexdigest(), selected=selected,
                  history=history, sensitivity=sensitivity, final_sha256=digest(folder / "final.pt"))
    persist(folder / "run.json", record)
    return record


def train(seed):
    assert hashes() == read(PROTOCOL)["hashes"]
    runtime, source, norm, _ = engine()
    data, pairs = prepare(runtime)
    for mode in MODES:
        train_one(runtime, source, norm, data, pairs, seed, mode)


def finish():
    runs = {mode: [read(RESULTS / "training" / mode / f"seed_{seed}" / "run.json") for seed in SEEDS]
            for mode in MODES}
    for trials in zip(*runs.values(), strict=True):
        assert len({(r["seed"], r["parent_sha256"], r["initial_sha256"], r["schedule_sha256"]) for r in trials}) == 1
        for trial in trials:
            assert trial["protocol_sha256"] == digest(PROTOCOL)
            assert digest(HERE / trial["selected"]["path"]) == trial["selected"]["sha256"]
    gate = {mode: expansion_result([r["selected"]["val"] for r in runs["A"]],
                                   [r["selected"]["val"] for r in runs[mode]]) for mode in ("B", "C")}
    equal = {mode: expansion_result([r["history"][-1]["val"] for r in runs["A"]],
                                    [r["history"][-1]["val"] for r in runs[mode]]) for mode in ("B", "C")}
    persist(RESULTS / "training_selection.json",
            dict(protocol_sha256=digest(PROTOCOL), modes=runs, expansion=gate, equal_steps=equal,
                 qualifies=[mode for mode, value in gate.items() if value["pass"]]))
    print("gate", gate, "equal steps", equal, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "train", "finish"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "lock":
        lock_training()
    elif args.stage == "finish":
        finish()
    elif args.seed is not None:
        train(args.seed)
    else:
        parser.error("--seed required")
