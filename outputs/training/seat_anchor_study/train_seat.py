"""Continue paired lower pose heads with ablated seat supervision."""
from hashlib import sha256
from time import perf_counter

import torch

from seat_supervision import (HERE,PARENT,RESULTS,MODES,follow,capture,load_start,real_loss,
                              source_states,swap_loss,target_positions)
from evidence_data import BENCH, HEIGHT
from pose_evidence import archive, conditioned, load_locator
from follow_model import directed_pairs, sensitivity
from direct_data import TRIPLES
from direct_model import digest, model_inputs, read, write
from train_height import auxiliary, wrapped
import train_direct as c

STEPS = 250


def rank(row):
    x = row["normal"]
    return (-x["strict"],-x["pose"]["match_contact"],-x["pose"]["seat"],row["swap"]["relative_error_mm"],
            -x["pose"]["physical"],x["pose"]["joint_mm"])


def trial(runtime,source,norm,seed,records,heads,bases,data,count,bench_pairs,height_pairs,val,val_pairs,geom,targets,mode):
    real,paired = MODES[mode]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+161037)
    model = load_start(source,seed,records,heads,bases)
    model.lower.train()
    optimizer = torch.optim.AdamW(model.lower.parameters(),lr=.00025,weight_decay=.004)
    folder = RESULTS/mode/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    weights = folder/"head.pt"
    schedule, log, best = sha256(),[],None
    triplets = torch.tensor(TRIPLES)
    for step in range(1,STEPS+1):
        ix = torch.cat((torch.randint(count,(4,),generator=rng),
                        torch.randint(len(data.items)-count,(4,),generator=rng)+count))
        views = triplets[torch.randint(len(triplets),(8,),generator=rng)]
        pairs = torch.cat((bench_pairs[torch.randint(len(bench_pairs),(2,),generator=rng)],
                           height_pairs[torch.randint(len(height_pairs),(2,),generator=rng)]))
        pair_views = triplets[torch.randint(len(triplets),(4,),generator=rng)]
        schedule.update(ix.numpy().tobytes()+views.numpy().tobytes()+pairs.numpy().tobytes()+pair_views.numpy().tobytes())
        loss = c.loss(runtime,data,model,norm,ix,views,True)
        loss = loss+auxiliary(runtime,model,data,norm,ix,views)
        loss = loss+swap_loss(runtime,model,norm,data,pairs,pair_views,geom,targets,paired)
        if real:
            loss = loss+real_loss(model,norm,data,ix,views,geom,targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.lower.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step%50==0:
            rows = c.evaluate(runtime,model.eval(),norm,val,val.neutral)
            for row in rows:
                feet = dict(zip(archive.SIDES,row["metrics"]["feet_mm"],strict=True))
                row["planted"] = all(-.1<=feet[side]<=5. for side in val.support[row["id"]])
            score = dict(step=step,normal=follow.metrics.summarize(rows),
                         swap=sensitivity(runtime.body,model,norm,val,val_pairs),loss=float(loss.detach()))
            log.append(score)
            if best is None or rank(score)<rank(best):
                best=score
                torch.save(model.lower.state_dict(),weights)
            model.lower.train()
            print(mode,seed,step,"strict",score["normal"]["strict"],"action and physical",
                  score["normal"]["pose"]["match_contact"],"seat",score["normal"]["pose"]["seat"],
                  "swap",round(score["swap"]["world_motion_mm"],2),flush=True)
    result = dict(**best,history=log,seed=seed,schedule=schedule.hexdigest(),start_sha256=records[seed]["sha256"],
                  path=weights.relative_to(HERE).as_posix(),sha256=digest(weights))
    write(folder/"training.json",result)
    return result


def run():
    begin = perf_counter()
    locator_path=follow.EVIDENCE/"results/locator_selection.json"
    previous=PARENT/"results/selection.json"
    recorded=read(previous)
    assert digest(locator_path)==recorded["locator_seal"]
    locator=load_locator(read(locator_path))
    runtime,model,norm = model_inputs()
    files=[capture(runtime,locator,root,phase) for root,phase in ((BENCH,"train"),(HEIGHT,"train"),(HEIGHT,"val"))]
    inputs = files[0][1].receipt|files[1][1].receipt|files[2][1].receipt
    assert inputs==recorded["receipt"]
    bench,height,val = (conditioned(data,observed["trained_locator"]) for data,_,observed in files)
    left,right,test = directed_pairs(bench),directed_pairs(height)+len(bench.items),directed_pairs(val)
    assert (len(left),len(right),len(test))==(48,72,24)
    data = wrapped(archive.merged(bench,height),runtime,False,True)
    geometry,targets = target_positions(runtime,data)
    print("training records",len(data.items),"seat ground truth range mm",
          float(targets[:,0].min()*1000),float(targets[:,0].max()*1000),"paired",len(left)+len(right),flush=True)
    starts,heads,bases,_,_ = source_states()
    results = {}
    for mode in MODES:
        trials = [trial(runtime,model,norm,seed,starts,heads,bases,data,len(bench.items),left,right,
                        val,test,geometry,targets,mode) for seed in starts]
        results[mode]=dict(trials=trials,representative=sorted(trials,key=rank)[1])
    for same in zip(*(x["trials"] for x in results.values()),strict=True):
        assert len({row["schedule"] for row in same})==1
    write(RESULTS/"selection.json",dict(modes=results,previous_sha256=digest(previous),receipt=inputs,
          locator_sha256=digest(locator_path),seconds=perf_counter()-begin,
          sealed={name:digest(HERE/name) for name in ("plan.md","build_blind.py","render_blind.py",
                    "seat_supervision.py","train_seat.py","assess_seat.py")}))
    print("nine seat checkpoints frozen",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
