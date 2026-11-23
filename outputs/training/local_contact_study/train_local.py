"""Train four matched variants of a direct contact-aware SMPL-X pose regressor."""
import argparse
from hashlib import sha256
from time import perf_counter

import torch

from local_data import (HERE, LOCATOR, PARENT, MODES, engine, captures, combine, historical, receipt_of, starts,
                        starting_model)
from contact_model import INPUT_WIDTH, ContactPose, contact_loss, contact_targets, with_geometry
from direct_data import TRIPLES
from direct_model import decode, digest, read, write
from train_height import auxiliary, wrapped
from gradient_model import amplitude, height_loss
from follow_model import directed_pairs
from assess_margin import evaluate, brief
import train_direct as c


def validation_rank(summary):
    whole = summary["all"]
    worst = min(cell["all_requirements"] / cell["pose"]["total"] for cell in summary["pair_kind"].values())
    return (-whole["all_requirements"], -worst, -whole["pose"]["match_contact"], -whole["pose"]["physical"],
            -whole["pose"]["action"], whole["pose"]["projection_px"])


def score_fields(runtime, model, norm, data):
    report = evaluate(runtime, model, norm, data)
    report["pair_kind"] = {}
    for kind in sorted({x["row"].get("pair_type", "history") for x in data.items}):
        indexes = [i for i,r in enumerate(data.items) if r["row"].get("pair_type", "history") == kind]
        report["pair_kind"][kind] = amplitude_summary([report["cases"][i] for i in indexes],
                                                     [data.items[i] for i in indexes], data.support)
    return report


from train_amplitude import summary as amplitude_summary


def sample_banks(old, new):
    # Each consecutive asset dataset retains per-pose/per-appearance ordering.
    banks, pair_banks = [], []
    offset = 0
    for data, batch in old:
        banks.append((torch.arange(len(data.items)) + offset, batch))
        pair_banks.append(directed_pairs(data) + offset)
        offset += len(data.items)
    pairs = directed_pairs(new)
    for kind in ("near", "far"):
        active = torch.tensor([item["row"]["pair_type"] == kind for item in new.items])
        banks.append((active.nonzero().flatten() + offset, 2))
        pair_banks.append(pairs[active[pairs[:,0]]] + offset)
    assert all(len(bank) for bank, _ in banks) and all(map(len, pair_banks))
    return banks, pair_banks


def trial(runtime, source, norm, stage_root, seed, mode, dataset, val, banks, pair_banks,
          geometry, floor, anchors, amount, every, starting, receipt):
    tick = perf_counter()
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 375621)
    frozen = starting_model(source, seed, starting)
    model = ContactPose(frozen, runtime.body, norm, mode)
    model.train()
    params = list(model.head.parameters())
    assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in params}
    with torch.no_grad():
        original = frozen(dataset.tokens[:2, :3, :INPUT_WIDTH])
        prediction = model(dataset.tokens[:2, :3])
        assert prediction.shape == (2, 69)
        torch.testing.assert_close(prediction, original, rtol=0., atol=0.)
    optimizer = torch.optim.AdamW(params, lr=.00030, weight_decay=.004)
    folder = stage_root / "results" / mode / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    weight, tail = folder / "head.pt", folder / "head_final.pt"
    assert not (folder / "training.json").exists(), folder
    signature, history, best = sha256(), [], None
    triples = torch.tensor(TRIPLES)
    trackers, seat_labels = geometry
    recording = []
    for step in range(1, amount + 1):
        ix = torch.cat([bank[torch.randint(len(bank),(size,),generator=rng)] for bank, size in banks])
        links = torch.cat([bank[torch.randint(len(bank),(1,),generator=rng)] for bank in pair_banks])
        views = triples[torch.randint(len(triples),(len(ix),),generator=rng)]
        paired_views = triples[torch.randint(len(triples),(len(links),),generator=rng)]
        signature.update(b"".join(x.numpy().tobytes() for x in (ix, links, views, paired_views)))
        selected = dataset.tokens[ix[:,None], views]
        raw, contact_logits, contact_xyz = model.predict(selected)
        emission = lambda tokens: raw
        loss = c.loss(runtime, dataset, emission, norm, ix, views, True)
        loss = loss + auxiliary(runtime, emission, dataset, norm, ix, views)
        q,t,_ = decode(emission, selected, norm)
        loss = loss + amplitude.mix.seat.anchor(amplitude.mix.seat.estimate(trackers,dataset,q,t,ix), seat_labels[ix])
        loss = loss + amplitude.foot_loss(dataset,q,t,ix,*floor,False)
        loss = loss + height_loss(dataset,q,t,ix,floor,False)
        loss = loss + amplitude.pair_loss(runtime,model,norm,dataset,links,paired_views,*floor[:2],False)
        if mode in ("C","D"):
            loss = loss + .25 * contact_loss(contact_logits, contact_xyz, tuple(y[ix] for y in anchors))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
        optimizer.step()
        recording.append(float(loss.detach()))
        if step % every == 0:
            validation = score_fields(runtime, model.eval(), norm, val)
            values = {k:validation[k] for k in ("all","contact","pair_kind")}
            entry = dict(step=step, loss=sum(recording)/len(recording), rank=validation_rank(values), validation=values)
            if best is None or entry["rank"] < best["rank"]:
                best = entry
                torch.save(model.head.state_dict(), weight)
            print(mode, seed, step, brief(validation), flush=True)
            history.append(entry)
            recording.clear()
            model.train()
    torch.save(model.head.state_dict(), tail)
    entry = dict(**best, history=history, seed=seed, mode=mode, path=weight.relative_to(stage_root).as_posix(),
                 sha256=digest(weight), final_sha256=digest(tail), final_path=tail.relative_to(stage_root).as_posix(),
                 initial_sha256=starting[0][seed]["sha256"], schedule=signature.hexdigest(), seconds=perf_counter()-tick,
                 receipt=receipt)
    write(folder / "training.json", entry)
    return entry


def run(stage, seed):
    stage_root = HERE / "pilot" if stage == "pilot" else HERE
    amount, every = (100,50) if stage == "pilot" else (400,100)
    runtime, source, norm, locator = engine()
    old = historical(runtime, locator)
    assert receipt_of(old) == read(PARENT)["receipt"]
    fresh = captures(runtime, locator, ((stage_root,"train"), (stage_root,"val")))
    receipt = receipt_of(old + fresh)
    # The parent locks this file before any independent assessment starts.
    folder = stage_root / "results"
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder/f"receipt_{seed}.json"
    write(receipt_path, receipt)
    bench, height, mix = [x[0] for x in old[:3]]
    new, validation = [x[0] for x in fresh]
    val = with_geometry(validation)
    banks,pair_banks = sample_banks([(bench,1),(height,1),(mix,2)],new)
    merged = with_geometry(combine(bench,height,mix,new))
    anchors = contact_targets(merged)
    dataset = wrapped(merged,runtime,False,True)
    geometry = amplitude.mix.seat.target_positions(runtime,dataset)
    floor = amplitude.mix.floor_targets(runtime,dataset)
    starting = starts()
    assert seed in starting[0] and len(new.items) == (32 if stage == "pilot" else 576)
    runs = [trial(runtime,source,norm,stage_root,seed,mode,dataset,val,banks,pair_banks,geometry,floor,
                  anchors,amount,every,starting,digest(receipt_path)) for mode in MODES]
    assert len({(r["seed"],r["schedule"],r["initial_sha256"]) for r in runs}) == 1
    print("matched weights locked", stage, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "formal"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run(args.stage,args.seed)

