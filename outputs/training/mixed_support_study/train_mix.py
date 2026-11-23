"""Compare old data, targeted mixed data, and mixed data with sole supervision."""
from hashlib import sha256
from time import perf_counter

import torch

from mix_model import HERE,SEAT,RESULTS,MODES,capture,floor_targets,floors,initial,starts,seat
from evidence_data import BENCH,HEIGHT
from pose_evidence import archive,conditioned,load_locator
from follow_model import directed_pairs
from direct_data import TRIPLES
from direct_model import decode,digest,model_inputs,read,write
from train_height import auxiliary,wrapped
import train_direct as c

STEPS = 250


def scores(rows,items,support):
    requested = [r for r in rows if r["action"] in ("left","right")]
    for r,item in zip(rows,items,strict=True):
        feet=dict(zip(archive.SIDES,r["metrics"]["feet_mm"],strict=True))
        r["planted"]=all(-.1<=feet[s]<=5. for s in support[item["row"]["id"]])
    side = sum((1 if r["action"]=="left" else -1)*(r["metrics"]["feet_mm"][0]-r["metrics"]["feet_mm"][1])>=8.
               for r in requested)
    return dict(**seat.follow.metrics.summarize(rows),lift_correct=side,lift_total=len(requested))


def rank(row):
    table=list(row["target"].values())
    strict=[x["strict"] for x in table]
    combined=[x["pose"]["match_contact"] for x in table]
    side=[x["lift_correct"] for x in table]
    return (-min(strict),-sum(strict),-sum(combined),-min(side),-sum(side),
            -sum(x["pose"]["physical"] for x in table),-row["old"]["strict"],row["old"]["pose"]["joint_mm"])


def trial(runtime,source,norm,seed,files,data,draws,swap_draws,val,validation_split,geometry,floor_data,mode):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+240137)
    model=initial(source,seed,files)
    model.lower.train()
    optimizer=torch.optim.AdamW(model.lower.parameters(),lr=.00020,weight_decay=.004)
    folder=RESULTS/mode/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"head.pt"
    full,actual,history,best=sha256(),sha256(),[],None
    triples=torch.tensor(TRIPLES)
    regions,targets=geometry
    for step in range(1,STEPS+1):
        old=[bank[torch.randint(len(bank),(4,),generator=rng)] for bank in draws[:2]]
        new=[bank[torch.randint(len(bank),(2,),generator=rng)] for bank in draws[2:]]
        old_pair=[bank[torch.randint(len(bank),(2,),generator=rng)] for bank in swap_draws[:2]]
        new_pair=[bank[torch.randint(len(bank),(1,),generator=rng)] for bank in swap_draws[2:]]
        views=triples[torch.randint(len(triples),(8,),generator=rng)]
        paired_views=triples[torch.randint(len(triples),(4,),generator=rng)]
        full.update(torch.cat((*old,*new)).numpy().tobytes()+torch.cat((*old_pair,*new_pair)).numpy().tobytes()
                    +views.numpy().tobytes()+paired_views.numpy().tobytes())
        ix=torch.cat(old if mode=="old_data" else (old[0][:2],old[1][:2],*new))
        swap=torch.cat(old_pair if mode=="old_data" else (old_pair[0][:1],old_pair[1][:1],*new_pair))
        actual.update(ix.numpy().tobytes()+swap.numpy().tobytes())
        loss=c.loss(runtime,data,model,norm,ix,views,True)+auxiliary(runtime,model,data,norm,ix,views)
        loss=loss+seat.swap_loss(runtime,model,norm,data,swap,paired_views,regions,targets,False)
        q,t,_=decode(model,data.tokens[ix[:,None],views],norm)
        loss=loss+seat.anchor(seat.estimate(regions,data,q,t,ix),targets[ix])
        if mode=="mixed_floor":
            loss=loss+floors(data,q,t,ix,*floor_data)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.lower.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step%50==0:
            rows=c.evaluate(runtime,model.eval(),norm,val,val.neutral)
            old_result=scores(rows[:validation_split],val.items[:validation_split],val.support)
            result={}
            for kind in ("bench","bed"):
                ids=[i for i,r in enumerate(val.items) if i>=validation_split and r["row"]["kind"]==kind]
                result[kind]=scores([rows[i] for i in ids],[val.items[i] for i in ids],val.support)
            score=dict(step=step,old=old_result,target=result,loss=float(loss.detach()))
            history.append(score)
            if best is None or rank(score)<rank(best):
                best=score
                torch.save(model.lower.state_dict(),path)
            model.lower.train()
            print(mode,seed,step,[(kind,x["strict"],x["pose"]["match_contact"],x["lift_correct"])
                  for kind,x in result.items()],flush=True)
    result=dict(**best,history=history,seed=seed,initial_sha256=files[0][seed]["sha256"],
                schedule=full.hexdigest(),used=actual.hexdigest(),path=path.relative_to(HERE).as_posix(),sha256=digest(path))
    write(folder/"training.json",result)
    return result


def run():
    start=perf_counter()
    locator_path=seat.follow.EVIDENCE/"results/locator_selection.json"
    prior=SEAT/"results/selection.json"
    old_record=read(prior)
    assert digest(locator_path)==old_record["locator_sha256"]
    detector=load_locator(read(locator_path))
    runtime,source,norm=model_inputs()
    raw=[capture(runtime,detector,root,phase) for root,phase in ((BENCH,"train"),(HEIGHT,"train"),(HEIGHT,"val"),
                                                               (HERE,"train"),(HERE,"val"))]
    merge_receipts=lambda items: {path:stamp for _,crops,_ in items for path,stamp in crops.receipt.items()}
    assert merge_receipts(raw[:3])==old_record["receipt"]
    bench,height,old_val,new,new_val=(conditioned(d,o["trained_locator"]) for d,_,o in raw)
    for target in (new,new_val):
        for existing in (bench,height,old_val):
            archive.verify_disjoint(target,existing)
    archive.verify_disjoint(new,new_val)
    old=archive.merged(bench,height)
    data=wrapped(archive.merged(old,new),runtime,False,True)
    val=archive.merged(old_val,new_val)
    val.neutral=old_val.neutral|new_val.neutral
    val.support=old_val.support|new_val.support
    new_ids=torch.arange(len(old.items),len(data.items))
    new_pairs=directed_pairs(new)+len(old.items)
    is_kind=lambda i,kind: data.items[int(i)]["row"]["kind"]==kind
    draws=[torch.arange(len(bench.items)),torch.arange(len(bench.items),len(old.items))]
    draws += [torch.tensor([int(i) for i in new_ids if is_kind(i,kind)]) for kind in ("bench","bed")]
    pair_draws=[directed_pairs(bench),directed_pairs(height)+len(bench.items)]
    pair_draws += [torch.stack([p for p in new_pairs if is_kind(p[0],kind)]) for kind in ("bench","bed")]
    assert [len(x) for x in draws]==[120,144,48,48]
    assert [len(x) for x in pair_draws]==[48,72,24,24]
    geom=seat.target_positions(runtime,data)
    floor=floor_targets(runtime,data)
    seeds=starts()
    print("input banks and paired banks",list(map(len,draws)),list(map(len,pair_draws)),flush=True)
    collected={}
    for mode in MODES:
        rows=[trial(runtime,source,norm,seed,seeds,data,draws,pair_draws,val,len(old_val.items),geom,floor,mode)
              for seed in seeds[0]]
        collected[mode]=dict(trials=rows,representative=sorted(rows,key=rank)[1])
    for a,b,candidate in zip(*(x["trials"] for x in collected.values()),strict=True):
        assert a["schedule"]==b["schedule"]==candidate["schedule"]
        assert a["used"]!=b["used"]==candidate["used"]
    write(RESULTS/"selection.json",dict(modes=collected,receipt=merge_receipts(raw),anchor_sha256=digest(prior),
          locator_sha256=digest(locator_path),elapsed_seconds=perf_counter()-start,
          sealed={file:digest(HERE/file) for file in ("plan.md","build_mixed.py","render_mixed.py","mix_model.py",
                                                     "train_mix.py","assess_mix.py")}))
    print("nine mixed-furniture checkpoints frozen",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
