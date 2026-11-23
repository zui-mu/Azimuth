"""Continue three matched groups with identical batches and separate contact penalties."""
from hashlib import sha256
from time import perf_counter

import torch

from margin_model import HERE, MODES, PARENT, RESULTS, margin_loss, planted_loss, previous, sources, starting_model
from gradient_model import amplitude, height_loss
from evidence_data import BENCH, HEIGHT
from pose_evidence import archive, conditioned, load_locator
from follow_model import directed_pairs
from direct_data import TRIPLES
from direct_model import decode, digest, model_inputs, read, write
from train_height import auxiliary, wrapped
from train_amplitude import rank, summary
import train_direct as c

STEPS = 150


def validation_rank(record):
    base = rank(record)
    return (*base[:2], record["both_planted_floor_bad"], *base[2:])



def trial(runtime, source, norm, seed, starts, data, banks, pairs, val, old_len, geometry, floor, mode):
    rng = torch.Generator().manual_seed(seed + 343757)
    model = starting_model(source, seed, starts)
    parameters = list(model.lower.adapters.requires_grad_(True).parameters())
    assert sum(p.requires_grad for p in model.parameters()) == len(parameters)
    assert model(data.tokens[:2, :3]).shape == (2, 69)
    optimizer = torch.optim.AdamW(parameters, lr=.00020, weight_decay=.004)
    signature, history, best = sha256(), [], None
    folder = RESULTS / mode / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "adapters.pt"
    triples = torch.tensor(TRIPLES)
    regions, labels = geometry
    validate = {kind: [i for i, item in enumerate(val.items) if i >= old_len and item["row"]["kind"] == kind]
                for kind in ("bench", "bed")}
    model.lower.adapters.train()
    for step in range(1, STEPS + 1):
        ix = torch.cat([bank[torch.randint(len(bank), (2,), generator=rng)] for bank in banks])
        links = torch.cat([bank[torch.randint(len(bank), (1,), generator=rng)] for bank in pairs])
        views = triples[torch.randint(len(triples), (8,), generator=rng)]
        paired_views = triples[torch.randint(len(triples), (4,), generator=rng)]
        signature.update(ix.numpy().tobytes() + links.numpy().tobytes() + views.numpy().tobytes() + paired_views.numpy().tobytes())
        loss = c.loss(runtime, data, model, norm, ix, views, True) + auxiliary(runtime, model, data, norm, ix, views)
        q, t, _ = decode(model, data.tokens[ix[:, None], views], norm)
        seat = amplitude.mix.seat
        seat_gaps = seat.estimate(regions, data, q, t, ix)
        loss = loss + seat.anchor(seat_gaps, labels[ix])
        loss = loss + amplitude.foot_loss(data, q, t, ix, *floor, False)
        loss = loss + height_loss(data, q, t, ix, floor, False)
        if mode == "planted_margin":
            sole_gaps = amplitude.predicted_gaps(data, q, t, ix, floor[0])
            loss = loss + .8 * planted_loss(sole_gaps, floor[2][ix])
        if mode == "seat_margin":
            loss = loss + .8 * margin_loss(seat_gaps[:, 0]).mean()
        loss = loss + amplitude.pair_loss(runtime, model, norm, data, links, paired_views, *floor[:2], False)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 50 == 0:
            rows = c.evaluate(runtime, model.eval(), norm, val, val.neutral)
            target = {kind: summary([rows[i] for i in ids], [val.items[i] for i in ids], val.support)
                      for kind, ids in validate.items()}
            floor_bad = sum(row["floor_hit"] > .1 and len(val.support[row["id"]]) == 2
                            for row in rows[old_len:])
            record = dict(step=step, loss=float(loss.detach()), target=target, both_planted_floor_bad=floor_bad,
                          old=summary(rows[:old_len], val.items[:old_len], val.support))
            history.append(record)
            if best is None or validation_rank(record) < validation_rank(best):
                best = record
                torch.save(model.lower.adapters.state_dict(), path)
            model.lower.adapters.train()
            print(mode, seed, step, "both planted floor failures", floor_bad, [(k, r["all_requirements"], r["lift_correct"],
                  round(r["raised_height_mae_mm"], 2)) for k,r in target.items()], flush=True)
    row = dict(**best, history=history, seed=seed, initial_sha256=starts[0][seed]["sha256"],
               schedule=signature.hexdigest(),
               path=path.relative_to(HERE).as_posix(), sha256=digest(path))
    write(folder / "training.json", row)
    return row


def run():
    started = perf_counter()
    parent = read(PARENT)
    assert digest(previous.PARENT) == parent["parent_sha256"]
    assert all(digest(previous.HERE / p) == stamp for p, stamp in parent["sealed"].items())
    locator_path = amplitude.mix.seat.follow.EVIDENCE / "results/locator_selection.json"
    assert digest(locator_path) == parent["locator_sha256"]
    locator = load_locator(read(locator_path))
    runtime, source, norm = model_inputs()
    mixed = amplitude.MIX
    files = [amplitude.capture(runtime, locator, root, phase) for root, phase in
             ((BENCH, "train"), (HEIGHT, "train"), (HEIGHT, "val"), (mixed, "train"), (mixed, "val"))]
    receipt = {key: stamp for _, crops, _ in files for key, stamp in crops.receipt.items()}
    assert receipt == parent["receipt"]
    bench, height, old_val, added, new_val = (conditioned(d, o["trained_locator"]) for d, _, o in files)
    before = archive.merged(bench, height)
    data = wrapped(archive.merged(before, added), runtime, False, True)
    val = archive.merged(old_val, new_val)
    val.neutral = old_val.neutral | new_val.neutral
    val.support = old_val.support | new_val.support
    offset = len(before.items)
    by_kind = lambda i: data.items[int(i)]["row"]["kind"]
    banks = [torch.arange(len(bench.items)), torch.arange(len(bench.items), offset)]
    banks += [torch.tensor([i for i in range(offset, len(data.items)) if by_kind(i) == kind]) for kind in ("bench", "bed")]
    added_pairs = directed_pairs(added) + offset
    pairs = [directed_pairs(bench), directed_pairs(height) + len(bench.items)]
    pairs += [torch.stack([pair for pair in added_pairs if by_kind(pair[0]) == kind]) for kind in ("bench", "bed")]
    assert list(map(len, banks)) == [120, 144, 48, 48] and list(map(len, pairs)) == [48, 72, 24, 24]
    geometry = amplitude.mix.seat.target_positions(runtime, data)
    floor = amplitude.mix.floor_targets(runtime, data)
    starts = sources()
    results = {}
    print("matched batch banks", list(map(len, banks)), list(map(len, pairs)), flush=True)
    for mode in MODES:
        runs = [trial(runtime, source, norm, seed, starts, data, banks, pairs, val, len(old_val.items), geometry,
                      floor, mode) for seed in starts[0]]
        results[mode] = dict(trials=runs, representative=sorted(runs, key=validation_rank)[1])
    for pair in zip(*(g["trials"] for g in results.values()), strict=True):
        assert len({(r["seed"], r["schedule"], r["initial_sha256"]) for r in pair}) == 1
    sealed = {name: digest(HERE / name) for name in ("plan.md", "margin_model.py", "train_margin.py",
                                                     "assess_margin.py", "build_blind.py", "render_blind.py")}
    write(RESULTS / "selection.json", dict(modes=results, receipt=receipt, locator_sha256=digest(locator_path),
          parent_sha256=digest(PARENT), seconds=perf_counter()-started, sealed=sealed))
    print("nine contact checkpoints frozen", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
