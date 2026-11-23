"""Fit matched controls with direct or paired lower-body supervision."""
from hashlib import sha256
from time import perf_counter

import torch

from follow_model import HERE, EVIDENCE, RESULTS, MODES, capture, directed_pairs, metrics, pair_loss, prior_model, sensitivity, sources
from evidence_data import BENCH, HEIGHT, digest, read
from pose_evidence import archive, conditioned, load_locator
from direct_data import TRIPLES
from direct_model import model_inputs, write
from train_height import auxiliary, wrapped
import train_direct as c

STEPS = 300


def rank(row):
    return (-row["normal"]["strict"],-row["normal"]["pose"]["match_contact"],row["swap"]["relative_error_mm"],
            -row["normal"]["pose"]["physical"],row["normal"]["pose"]["joint_mm"])


def trial(runtime,source,norm,entry,base,data,bench_count,bench_pairs,height_pairs,val,val_pairs,mode):
    seed = entry["seed"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+112594)
    paired,masked = MODES[mode]
    model = prior_model(source,entry,base,masked)
    model.lower.train()
    optimizer = torch.optim.AdamW(model.lower.parameters(),lr=.00040,weight_decay=.004)
    folder = RESULTS/mode/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    weight = folder/"head.pt"
    triplets = torch.tensor(TRIPLES)
    schedule, history, best = sha256(),[],None
    for step in range(1,STEPS+1):
        actual = torch.cat((torch.randint(bench_count,(4,),generator=generator),
                            torch.randint(len(data.items)-bench_count,(4,),generator=generator)+bench_count))
        views = triplets[torch.randint(len(triplets),(8,),generator=generator)]
        pairs = torch.cat((bench_pairs[torch.randint(len(bench_pairs),(2,),generator=generator)],
                           height_pairs[torch.randint(len(height_pairs),(2,),generator=generator)]))
        pair_views = triplets[torch.randint(len(triplets),(4,),generator=generator)]
        schedule.update(actual.numpy().tobytes()+views.numpy().tobytes()+pairs.numpy().tobytes()+pair_views.numpy().tobytes())
        loss = c.loss(runtime,data,model,norm,actual,views,True)
        loss += auxiliary(runtime,model,data,norm,actual,views)
        if paired:
            loss += .85*pair_loss(runtime.body,model,norm,data,pairs,pair_views)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.lower.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step%50==0:
            rows = c.evaluate(runtime,model.eval(),norm,val,val.neutral)
            for row,item in zip(rows,val.items,strict=True):
                feet = dict(zip(archive.SIDES,row["metrics"]["feet_mm"],strict=True))
                row["planted"] = all(-.1<=feet[side]<=5. for side in val.support[item["row"]["id"]])
            swap = sensitivity(runtime.body,model,norm,val,val_pairs)
            score = dict(step=step,normal=metrics.summarize(rows),swap=swap,loss=float(loss.detach()))
            history.append(score)
            if best is None or rank(score)<rank(best):
                best = score
                torch.save(model.lower.state_dict(),weight)
            model.lower.train()
            print(mode,seed,step,"strict",score["normal"]["strict"],"action and physical",
                  score["normal"]["pose"]["match_contact"],"swap",round(swap["world_motion_mm"],2),
                  "delta error",round(swap["relative_error_mm"],2),flush=True)
    record = dict(**best,seed=seed,history=history,source_sha256=entry["sha256"],schedule=schedule.hexdigest(),
                  path=weight.relative_to(HERE).as_posix(),sha256=digest(weight))
    write(folder/"training.json",record)
    return record


def run():
    start = perf_counter()
    locator_seal=EVIDENCE/"results/locator_selection.json"
    pose_seal=EVIDENCE/"results/pose_selection.json"
    upstream=read(pose_seal)
    locator=load_locator(read(locator_seal))
    assert digest(locator_seal)==upstream["locator_seal"]
    runtime,source,norm = model_inputs()
    rows,smpl,_,_ = sources()
    loaded = [(a,crops,observed) for a,crops,observed in (
        capture(runtime,locator,BENCH,"train"),capture(runtime,locator,HEIGHT,"train"),
        capture(runtime,locator,HEIGHT,"val"))]
    receipt = loaded[0][1].receipt|loaded[1][1].receipt|loaded[2][1].receipt
    assert receipt==upstream["receipts"]
    bench,height,val = (conditioned(data,observed["trained_locator"]) for data,_,observed in loaded)
    count = len(bench.items)
    left,right,test = directed_pairs(bench),directed_pairs(height)+count,directed_pairs(val)
    assert (len(left),len(right),len(test))==(48,72,24)
    print("real input groups",len(bench.items)+len(height.items),"training and validation swaps",
          len(left)+len(right),len(test),flush=True)
    merged = wrapped(archive.merged(bench,height),runtime,False,True)
    modes = {}
    for mode in MODES:
        records = [trial(runtime,source,norm,entry,smpl[seed],merged,count,left,right,val,test,mode)
                   for seed,entry in rows.items()]
        modes[mode] = dict(trials=records,representative=sorted(records,key=rank)[1])
    assert all(len({row["schedule"] for row in group})==1 for group in zip(
        *(entry["trials"] for entry in modes.values()),strict=True))
    write(RESULTS/"selection.json",dict(modes=modes,pose_seal=digest(pose_seal),locator_seal=digest(locator_seal),
          previous_height_sha256=digest(HEIGHT/"results/selection.json"),receipt=receipt,seconds=perf_counter()-start,
          sealed={name:digest(HERE/name) for name in ("plan.md","build_blind.py","render_blind.py",
                   "follow_model.py","train_follow.py","assess_follow.py")}))
    print("all nine paired-follow checkpoints frozen",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
