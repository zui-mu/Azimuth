"""Run matched geometry and visual evidence experiments on sealed inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from cohort import HERE, LOCK, PRIOR
from bar_data import engine, matched, training_data
from bar_metrics import measure, ranking, short
from bar_model import paired_displacement
from direct_model import decode, digest, read, write
from geometry_probe import MODES, make_geometry_probe
from train_height import auxiliary
import train_direct as core

RESULTS = HERE / "results"
SEEDS = (343701, 343702, 343703)
STEPS = 360
INTERVAL = 120
LEARNING_RATE = 0.001
VISUAL_MODES = ("predicted", "reference")


def select_rows(data, lock):
    ids = torch.tensor(lock["indices"])
    cameras = tuple(lock["cameras"])
    items = [data.items[i] for i in ids]
    assets = {item["row"]["furniture"] for item in items}
    which = [i for i, asset in enumerate(data.assets) if asset in assets]
    present = {name: data.assets[name] for name in data.assets if name in assets}
    remap = torch.full((len(data.assets),), -1, dtype=torch.long)
    remap[which] = torch.arange(len(which))
    return SimpleNamespace(items=items, tokens=data.tokens[ids][:, cameras], q=data.q[ids], t=data.t[ids],
                           joints=data.joints[ids], surfaces=data.surfaces[ids], groups=remap[data.groups[ids]],
                           assets=present, widgets=[data.widgets[i] for i in which],
                           neutral=data.neutral, support=data.support)


def load_sets(runtime):
    seal = read(LOCK)
    assert digest(PRIOR / "prepared.json") == seal["prepared_sha256"]
    assert digest(HERE / "cohort.py") == seal["selection_rule_sha256"]
    train, val = training_data(runtime)
    groups = {key: select_rows(data, seal["split"][key]) for key, data in (("train", train), ("val", val))}
    for key, data in groups.items():
        expected = [identity for pair in seal["split"][key]["pairs"] for identity in pair["pose_ids"]]
        assert [item["row"]["id"] for item in data.items] == expected
        assert len(data.items) == 24 and data.tokens.shape[1] == 3
        by_tag = matched(data)
        assert by_tag["conflict"].tolist() == [[i, i + 1] for i in range(0, 16, 2)]
        assert by_tag["far"].tolist() == [[i, i + 1] for i in range(16, 24, 2)]
    return groups


def step_batches(count, conflicts, seed, steps):
    generator = torch.Generator().manual_seed(seed + 100719)
    for _ in range(steps):
        a = 2 * torch.cat((torch.randint(conflicts, (2,), generator=generator),
                           torch.randint(conflicts, count // 2, (1,), generator=generator)))
        yield torch.cat((a, a + 1))


def cached_inference(tokens, predictions):
    if len(tokens) != len(predictions) or predictions.shape[1:] != (69,):
        raise ValueError("Expected 69 parameters for every fixed input")
    def key(x):
        return x.contiguous().numpy().tobytes()
    values = {}
    for item, prediction in zip(tokens, predictions, strict=True):
        name = key(item)
        if name in values and not torch.equal(values[name], prediction):
            raise ValueError("Different outputs for identical input tokens")
        values[name] = prediction
    def forward(picked):
        if torch.equal(picked, tokens):
            return predictions
        if len(picked) != 1 or key(picked[0]) not in values:
            raise ValueError("Evaluation requested a changed input")
        return values[key(picked[0])][None]
    return forward


@torch.no_grad()
def evaluate(runtime, norm, data, raw):
    return measure(runtime, cached_inference(data.tokens, raw), norm, data)


def visualize_metrics(summary):
    return dict(short(summary), projection_px=round(summary["all"]["pose"]["projection_px"], 4),
                seat_fail=summary["contact"]["all"]["seat"], floor_fail=summary["contact"]["all"]["floor"],
                unsupported=summary["contact"]["all"]["unsupported"])


class VisualHead(nn.Sequential):
    def __init__(self, visual_width, geom_model, geometry_features):
        super().__init__(nn.LayerNorm(geometry_features + 69 + visual_width),
                         nn.Linear(geometry_features + 69 + visual_width, 80), nn.SiLU(),
                         nn.Linear(80, len(geom_model.previous.indices)))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


@torch.no_grad()
def freeze_features(model, data, visual=None):
    base, features = model.extract(data.tokens)
    torch.testing.assert_close(model(data.tokens), model.predict_from_features(base, features))
    if visual is None:
        return base, features
    final_geometry = model.predict_from_features(base, features)
    return final_geometry, torch.cat((features, final_geometry, visual), dim=1)


def train_loss(runtime, norm, data, ids, values):
    views = torch.arange(3).expand(len(ids), 3)
    emit = lambda _: values
    loss = core.loss(runtime, data, emit, norm, ids, views, True)
    loss = loss + auxiliary(runtime, emit, data, norm, ids, views)
    q, t, _ = decode(emit, data.tokens[ids], norm)
    joints = core.fk(runtime.body, q, t)
    target = paired_displacement(data.joints[ids])
    delta = paired_displacement(joints)
    return loss + .65 * F.smooth_l1_loss(delta / .035, target / .035, beta=.30)


def persist(path, records):
    temp = path.with_suffix(path.suffix + ".part")
    write(temp, records)
    temp.replace(path)


def trial(runtime, source, norm, datasets, stage, seed, mode, visual=None, geometry=None):
    torch.manual_seed(seed)
    geometry_mode = mode if stage == "geometry" else geometry["mode"]
    model, parent_weight = make_geometry_probe(runtime, source, norm, seed, geometry_mode)
    if geometry:
        path = HERE / geometry["selected"]["path"]
        assert digest(path) == geometry["selected"]["sha256"]
        model.head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.requires_grad_(False)
    cache = {name: freeze_features(model, data, None if visual is None else visual[name][mode])
             for name, data in datasets.items()}
    if geometry:
        width_visual = visual["train"][mode].shape[1]
        head = VisualHead(width_visual, model, cache["train"][1].shape[1] - 69 - width_visual)
    else:
        head = model.head

    def predict(name, ids=None):
        initial, features = cache[name]
        if ids is not None:
            initial, features = initial[ids], features[ids]
        return initial.index_add(1, model.previous.indices, head(features))

    shared_initial = digest_state(head)
    with torch.no_grad():
        torch.testing.assert_close(predict("train"), cache["train"][0], atol=0., rtol=0.)
    task = RESULTS / stage / mode / f"seed_{seed}"
    task.mkdir(parents=True, exist_ok=True)
    if (task / "run.json").is_file():
        record = read(task / "run.json")
        assert record["cohort_sha256"] == digest(LOCK) and record["runner_sha256"] == digest(Path(__file__))
        assert record["probe_sha256"] == digest(HERE/"geometry_probe.py")
        assert record["steps"] == STEPS and record["parent_sha256"] == parent_weight
        if geometry:
            assert record["geometry_weight_sha256"] == geometry["selected"]["sha256"]
            assert record["visual_cache_sha256"] == digest(HERE/"visible_features.pt")
        return record

    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=.004)
    schedule = sha256()
    best = None
    history, losses = [], []
    start = perf_counter()
    for step, ids in enumerate(step_batches(len(datasets["train"].items), 8, seed, STEPS), 1):
        schedule.update(ids.numpy().tobytes())
        loss = train_loss(runtime, norm, datasets["train"], ids, predict("train", ids))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % INTERVAL:
            continue
        head.eval()
        train, val = [evaluate(runtime, norm, datasets[name], predict(name).detach()) for name in ("train", "val")]
        record = dict(step=step, mean_loss=sum(losses)/len(losses),
                      train=visualize_metrics(train), val=visualize_metrics(val), rank=ranking(val))
        losses.clear()
        history.append(record)
        if best is None or record["rank"] < best["rank"]:
            best = record.copy()
            torch.save(head.state_dict(), task / "selected.pt")
            persist(task / "selected.json", {"train": train, "val": val})
        if step == STEPS:
            torch.save(head.state_dict(), task / "final.pt")
            persist(task / "final.json", {"train": train, "val": val})
        print(stage, seed, mode, step, "train", record["train"], "val", record["val"], flush=True)
        head.train()
    best["path"] = (task / "selected.pt").relative_to(HERE).as_posix()
    best["sha256"] = digest(HERE / best["path"])
    record = dict(stage=stage, mode=mode, seed=seed, cohort_sha256=digest(LOCK),
                  parent_sha256=parent_weight, runner_sha256=digest(Path(__file__)),
                  probe_sha256=digest(HERE/"geometry_probe.py"),
                  geometry_mode=geometry_mode, geometry_weight_sha256=geometry["selected"]["sha256"] if geometry else None,
                  visual_cache_sha256=digest(HERE/"visible_features.pt") if geometry else None,
                  initial_sha256=shared_initial, schedule_sha256=schedule.hexdigest(), steps=STEPS,
                  learning_rate=LEARNING_RATE, history=history, selected=best,
                  final_path=(task / "final.pt").relative_to(HERE).as_posix(), final_sha256=digest(task / "final.pt"),
                  elapsed_seconds=perf_counter() - start)
    persist(task / "run.json", record)
    return record


def digest_state(module):
    h = sha256()
    for name, tensor in module.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def select_geometry():
    data = load_trials("geometry", MODES)
    def rank_group(mode):
        # Use matched seed medians. A tie keeps the less complex feature set.
        return (*sorted(row["selected"]["rank"] for row in data[mode])[1], MODES.index(mode))
    choice = min(MODES, key=rank_group)
    selection = dict(cohort_sha256=digest(LOCK), mode=choice, modes=data)
    persist(RESULTS / "geometry_selection.json", selection)
    print("fixed geometry", choice, {name: rank_group(name) for name in MODES}, flush=True)


def load_trials(stage, modes):
    runs = {mode: [read(RESULTS / stage / mode / f"seed_{s}" / "run.json") for s in SEEDS] for mode in modes}
    for trials in zip(*runs.values(), strict=True):
        assert len({(r["seed"], r["initial_sha256"], r["schedule_sha256"], r["parent_sha256"]) for r in trials}) == 1
        for row in trials:
            assert digest(HERE / row["selected"]["path"]) == row["selected"]["sha256"]
            assert digest(HERE / row["final_path"]) == row["final_sha256"]
    return runs


def run(stage, seed):
    runtime, source, norm, _ = engine()
    datasets = load_sets(runtime)
    print("data loaded", stage, seed, {key: len(d.items) for key, d in datasets.items()}, flush=True)
    if stage == "geometry":
        for mode in MODES:
            trial(runtime, source, norm, datasets, stage, seed, mode)
    else:
        locked = read(RESULTS / "geometry_selection.json")
        assert locked["cohort_sha256"] == digest(LOCK)
        selected = next(row for row in locked["modes"][locked["mode"]] if row["seed"] == seed)
        archive = torch.load(HERE / "visible_features.pt", weights_only=True, map_location="cpu")
        assert archive["cohort_sha256"] == digest(LOCK)
        assert read(HERE / "visible_audit.json")["features_sha256"] == digest(HERE / "visible_features.pt")
        visual = {key: archive[key] for key in datasets}
        for key, data in datasets.items():
            features = visual[key]
            assert all(features[mode].shape == (len(data.items), 40) for mode in VISUAL_MODES)
            torch.testing.assert_close(features["predicted"][:, 30:], features["reference"][:, 30:])
        for mode in VISUAL_MODES:
            trial(runtime, source, norm, datasets, stage, seed, mode, visual, selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("geometry", "select", "vision"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage == "select":
        select_geometry()
    elif args.seed is not None:
        run(args.stage, args.seed)
    else:
        parser.error("--seed required for a training stage")
