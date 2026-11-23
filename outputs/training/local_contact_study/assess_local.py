"""Lock validation choices, then compare direct outputs and paired geometry probes."""
import argparse

import torch

from local_data import HERE, PRIOR, PARENT, LOCATOR, MODES, captures, engine, starts, starting_model
from contact_model import ContactPose, FEATURES, INPUT_WIDTH, with_geometry
from assess_height import check_receipts
from direct_model import decode, digest, read, write
from evidence_data import HEIGHT
from pose_evidence import FURNITURE
from follow_model import FOOT_JOINTS
from assess_margin import brief
from train_local import score_fields, validation_rank
import train_direct as core


def stage_path(stage):
    return HERE / "pilot" if stage == "pilot" else HERE


def load_checkpoint(source, runtime, norm, starting, root, row, final=False):
    kind = "final_" if final else ""
    path = root / row[kind + "path"]
    assert digest(path) == row[kind + "sha256"]
    assert row["initial_sha256"] == starting[0][row["seed"]]["sha256"]
    pose = ContactPose(starting_model(source, row["seed"], starting), runtime.body, norm, row["mode"])
    pose.head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return pose.eval().requires_grad_(False)


def lock(stage):
    root = stage_path(stage)
    folder = root / "results"
    ids = (343702,) if stage == "pilot" else tuple(starts()[0])
    raw = {mode: [read(folder / mode / f"seed_{seed}" / "training.json") for seed in ids] for mode in MODES}
    hashes = [digest(folder / f"receipt_{seed}.json") for seed in ids]
    assert len(set(hashes)) == 1
    for matched in zip(*raw.values(), strict=True):
        assert len({(x["seed"],x["schedule"],x["initial_sha256"],x["receipt"]) for x in matched}) == 1
    for rows in raw.values():
        for row in rows:
            for prefix in ("", "final_"):
                assert digest(root / row[prefix+"path"]) == row[prefix+"sha256"]
    modes = {mode:dict(trials=rows, representative=sorted(rows, key=lambda r:validation_rank(r["validation"]))[len(ids)//2])
             for mode,rows in raw.items()}
    record = dict(modes=modes, stage=stage, receipt=f"receipt_{ids[0]}.json", receipt_sha256=hashes[0],
                  parent_sha256=digest(PARENT),locator_sha256=digest(LOCATOR))
    for name in ("train_local.py", "contact_model.py", "local_data.py", "assess_local.py", "plan.md"):
        record.setdefault("scripts", {})[name] = digest(HERE / name)
    write(folder / "selection.json", record)
    print("selection sealed", stage, len(ids)*len(MODES), flush=True)
    return record


@torch.no_grad()
def paired_geometry(runtime, model, norm, data, rows):
    cells = {}
    for index, item in enumerate(data.items):
        record = item["row"]
        if "matched_id" not in record:
            continue
        key = (record["matched_id"], item["look"])
        cells.setdefault(key, {})[record["variant"]] = index
    if not cells:
        return {}
    assert all(set(p) == {"a", "b"} for p in cells.values())
    pairs = torch.tensor([(pair["a"],pair["b"]) for pair in cells.values()])
    a,b = pairs.unbind(dim=1)
    tokens = data.tokens[a]
    alternate = torch.cat((tokens[...,:INPUT_WIDTH], data.tokens[b,...,INPUT_WIDTH:]), dim=-1)
    # Only the new geometric input varies; the six original dimensions and photos stay fixed.
    assert torch.equal(tokens[...,FEATURES-6:FEATURES], data.tokens[b,...,FEATURES-6:FEATURES])
    q,t,_ = decode(model, alternate, norm)
    altered = core.fk(runtime.body,q,t)[:,FOOT_JOINTS]
    saved = torch.tensor([r["joints"] for r in rows], dtype=altered.dtype)[:,FOOT_JOINTS]
    target = data.joints[:,FOOT_JOINTS]
    stats = {}
    for kind in ("near","far"):
        pick = torch.tensor([data.items[i]["row"]["pair_type"]==kind for i in a], dtype=torch.bool)
        if not pick.any():
            continue
        actual_motion = (saved[b]-saved[a])[pick]
        target_motion = (target[b]-target[a])[pick]
        counterfactual = (altered-saved[a])[pick]
        good = [int(i) for i in pick.nonzero().flatten()]
        stats[kind] = dict(pairs=len(good),
             target_mm=float(target_motion.norm(dim=-1).mean()*1000.),
             paired_error_mm=float((actual_motion-target_motion).norm(dim=-1).mean()*1000.),
             moved_with_geometry_input_mm=float(counterfactual.norm(dim=-1).mean()*1000.),
             both_physical=sum(rows[a[i]]["collision_free"] and rows[a[i]]["seat_supported"] and
                               rows[b[i]]["collision_free"] and rows[b[i]]["seat_supported"] for i in good))
    return stats


def measure(runtime, model, norm, data):
    row = score_fields(runtime, model, norm, data)
    row["geometry_probe"] = paired_geometry(runtime, model, norm, data, row["cases"])
    return row


def assess(stage):
    root = stage_path(stage)
    results = root / "results"
    choice_path = results / "selection.json"
    choice = read(choice_path)
    assert choice["stage"]==stage
    assert digest(PARENT)==choice["parent_sha256"] and digest(LOCATOR)==choice["locator_sha256"]
    assert all(digest(HERE / p)==stamp for p,stamp in choice["scripts"].items())
    assert digest(results / choice["receipt"]) == choice["receipt_sha256"]
    runtime, source, norm, locator = engine()
    starting = starts()
    phase = "val" if stage == "pilot" else "blind"
    data_raw,_,_ = captures(runtime,locator,((root,phase),))[0]
    if stage != "pilot":
        receipts = read(results / choice["receipt"]) | read(HEIGHT/"results/selection.json")["train_val_receipt"]
        check_receipts(data_raw, [], {"train_val_receipt":receipts})
    data = with_geometry(data_raw)
    reference = read(PARENT)["modes"]["control"]["representative"]
    models = {mode:load_checkpoint(source,runtime,norm,starting,root,g["representative"]) for mode,g in choice["modes"].items()}
    all_results = {phase: {}}
    prior_pose = starting_model(source,reference["seed"],starting)
    all_results[phase]["prior"] = measure(runtime, lambda x: prior_pose(x[...,:INPUT_WIDTH]), norm, data)
    seed_stats = {}
    for mode, weights in choice["modes"].items():
        stats = {}
        for row in weights["trials"]:
            seed = str(row["seed"])
            is_rep = row["seed"]==weights["representative"]["seed"]
            model = models[mode] if is_rep else load_checkpoint(source,runtime,norm,starting,root,row)
            evaluated = measure(runtime,model,norm,data)
            if is_rep:
                all_results[phase][mode] = evaluated
            tail = load_checkpoint(source,runtime,norm,starting,root,row,True)
            equal_step = measure(runtime,tail,norm,data) if row["step"] != row["history"][-1]["step"] else evaluated
            stats[seed] = dict(selected=brief(evaluated), final=brief(equal_step), pair_kind=evaluated["pair_kind"],
                               geometry_probe=evaluated["geometry_probe"])
            print(phase,mode,seed,brief(evaluated),evaluated["geometry_probe"],flush=True)
        seed_stats[mode] = stats
    if stage != "pilot":
        older = __import__("margin_model").previous.amplitude
        known = (("latest_replay",PRIOR),("gradient_replay",__import__("margin_model").previous.HERE),
                 ("mixed_replay",older.MIX),("seat_replay",older.mix.SEAT),("furniture_replay",FURNITURE))
        optional = tuple((f"{name}_only",HERE/"axis"/name) for name in ("camera","pose","furniture"))
        for label,path in known+optional:
            if not (path/"captures/blind.json").is_file():
                continue
            replay,_,_ = captures(runtime,locator,((path,"blind"),))[0]
            replay = with_geometry(replay)
            scores = {"prior":brief(measure(runtime,lambda x: prior_pose(x[...,:INPUT_WIDTH]),norm,replay))}
            for key,net in models.items():
                scores[key] = brief(measure(runtime,net,norm,replay))
            all_results[label] = scores
            print(label,scores,flush=True)
    release = {}
    if stage != "pilot":
        for key in MODES:
            row = all_results[phase][key]["all"]
            n = row["pose"]["total"]
            release[key] = dict(physics=row["pose"]["physical"]==n, joint=row["all_requirements"]>=.9*n,
                replay=all(batch[key]["joint"]>=batch["prior"]["joint"] for name,batch in all_results.items()
                           if name.endswith("_replay")))
    write(results/"evaluation.json",dict(stage=stage, results=all_results, seed_stats=seed_stats,
          release=release, selection_sha256=digest(choice_path), test_receipt=data_raw.receipt))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("lock","assess"))
    parser.add_argument("stage",choices=("pilot","formal"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    (lock if args.action=="lock" else assess)(args.stage)

