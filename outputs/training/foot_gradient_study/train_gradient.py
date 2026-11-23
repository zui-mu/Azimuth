"""Train two matched gradient routes on the existing mixed furniture captures."""
from hashlib import sha256
from time import perf_counter

import torch

from gradient_model import HERE, MODES, PARENT, RESULTS, SplitLower, amplitude, height_loss, sources, starting_model
from evidence_data import BENCH, HEIGHT
from pose_evidence import archive, conditioned, load_locator
from follow_model import directed_pairs
from direct_data import TRIPLES
from direct_model import decode, digest, model_inputs, read, write
from train_height import auxiliary, wrapped
from train_amplitude import rank, summary
import train_direct as c

STEPS = 150


def gradient_check(model, data, q, t, ix, floor):
    """Inspect the isolated term on real LBS vertices and one actual pose per side."""
    direction = floor[2][ix]
    stats = {}
    for side_name, side in (("left", 1), ("right", -1)):
        selected = (direction == side).nonzero().flatten()[:1]
        if len(selected) == 0:
            continue
        parameters = tuple(layer.bias for layer in model.lower.adapters)
        controls = []
        for routed in (False, True):
            value = height_loss(data, q[selected], t[selected], ix[selected], floor, routed)
            grads = torch.autograd.grad(value, parameters, retain_graph=True)
            controls.append((float(value.detach()), [float(grad.norm()) for grad in grads]))
        assert controls[0][0] == controls[1][0], controls
        target = 0 if side == 1 else 1
        full, routed = controls[0][1], controls[1][1]
        assert routed[target] == full[target] and routed[target] > 0., controls
        assert routed[1-target] == routed[2] == 0. and full[2] > 0., controls
        stats[side_name] = dict(full=full, routed=routed)
    return stats


def trial(runtime, source, norm, seed, starts, data, banks, pairs, val, old_len, geometry, floor, mode):
    rng = torch.Generator().manual_seed(seed + 343757)
    model = starting_model(source, seed, starts)
    views_check = data.tokens[:2, :3]
    with torch.no_grad():
        expected = model(views_check)
    model.lower = SplitLower(model.lower, model.indices)
    with torch.no_grad():
        torch.testing.assert_close(model(views_check), expected, rtol=0., atol=0.)
    assert expected.shape == (2, 69)
    parameters = list(model.lower.adapters.parameters())
    assert sum(p.requires_grad for p in model.parameters()) == len(parameters)
    optimizer = torch.optim.AdamW(parameters, lr=.00020, weight_decay=.004)
    signature, history, evidence, best = sha256(), [], {}, None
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
        if len(evidence) < 2:
            evidence.update(gradient_check(model, data, q, t, ix, floor))
        loss = loss + amplitude.mix.seat.anchor(amplitude.mix.seat.estimate(regions, data, q, t, ix), labels[ix])
        loss = loss + amplitude.foot_loss(data, q, t, ix, *floor, False)
        loss = loss + height_loss(data, q, t, ix, floor, mode == "lifted_leg_only")
        loss = loss + amplitude.pair_loss(runtime, model, norm, data, links, paired_views, *floor[:2], False)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 50 == 0:
            rows = c.evaluate(runtime, model.eval(), norm, val, val.neutral)
            target = {kind: summary([rows[i] for i in ids], [val.items[i] for i in ids], val.support)
                      for kind, ids in validate.items()}
            record = dict(step=step, loss=float(loss.detach()), target=target,
                          old=summary(rows[:old_len], val.items[:old_len], val.support))
            history.append(record)
            if best is None or rank(record) < rank(best):
                best = record
                torch.save(model.lower.adapters.state_dict(), path)
            model.lower.adapters.train()
            print(mode, seed, step, [(k, r["all_requirements"], r["lift_correct"],
                  round(r["raised_height_mae_mm"], 2)) for k,r in target.items()], flush=True)
    assert set(evidence) == {"left", "right"}
    row = dict(**best, history=history, seed=seed, initial_sha256=starts[0][seed]["sha256"],
               schedule=signature.hexdigest(), gradient_check=evidence,
               path=path.relative_to(HERE).as_posix(), sha256=digest(path))
    write(folder / "training.json", row)
    return row


def run():
    started = perf_counter()
    parent = read(PARENT)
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
        results[mode] = dict(trials=runs, representative=sorted(runs, key=rank)[1])
    for pair in zip(*(g["trials"] for g in results.values()), strict=True):
        assert len({(r["seed"], r["schedule"], r["initial_sha256"]) for r in pair}) == 1
    sealed = {name: digest(HERE / name) for name in ("plan.md", "gradient_model.py", "train_gradient.py",
                                                     "assess_gradient.py", "build_blind.py", "render_blind.py")}
    write(RESULTS / "selection.json", dict(modes=results, receipt=receipt, locator_sha256=digest(locator_path),
          parent_sha256=digest(PARENT), seconds=perf_counter()-started, sealed=sealed))
    print("six gradient checkpoints frozen", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
