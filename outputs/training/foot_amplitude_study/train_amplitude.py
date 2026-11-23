"""Use identical mixed batches to compare lifted-sole losses."""
from hashlib import sha256
from time import perf_counter

import torch

from amplitude_model import HERE,MIX,RESULTS,MODES,beginnings,capture,foot_loss,mix,pair_loss,start
from evidence_data import BENCH,HEIGHT
from pose_evidence import archive,conditioned,load_locator
from follow_model import directed_pairs
from direct_data import TRIPLES
from direct_model import decode,digest,model_inputs,read,write
from train_height import auxiliary,wrapped
from train_mix import scores
import train_direct as c

STEPS=250


def summary(rows,items,support):
    result=scores(rows,items,support)
    lifted=0
    errors=[]
    passed=0
    for row,item in zip(rows,items,strict=True):
        truth=item["row"]
        side=truth.get("lifted_side")
        good=True
        if side and truth["action"] in ("left","right"):
            idx=archive.SIDES.index(side)
            feet=row["metrics"]["feet_mm"]
            clear=feet[idx]-feet[1-idx]
            good=clear>=8.
            lifted+=1
            errors.append(abs(feet[idx]-truth["height_mm"][side]))
        passed += row["complete"] and row["planted"] and good
    assert lifted==result["lift_total"]
    result["all_requirements"]=passed
    result["raised_height_mae_mm"]=sum(errors)/len(errors) if errors else None
    return result


def rank(row):
    groups=list(row["target"].values())
    combo=[g["all_requirements"] for g in groups]
    lift=[g["lift_correct"] for g in groups]
    return (-min(combo),-sum(combo),-min(lift),-sum(lift),-sum(x["pose"]["physical"] for x in groups),
            -row["old"]["all_requirements"],sum(x["raised_height_mae_mm"] for x in groups))


def trial(runtime,source,norm,seed,begin,data,banks,pairs,val,old_len,geometry,floor,mode):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+343757)
    model=start(source,seed,begin)
    model.lower.train()
    use_height,use_pair=MODES[mode]
    opt=torch.optim.AdamW(model.lower.parameters(),lr=.00020,weight_decay=.004)
    folder=RESULTS/mode/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"head.pt"
    signature,history,best=sha256(),[],None
    triplets=torch.tensor(TRIPLES)
    reg,labels=geometry
    soles,foot_labels,sides=floor
    for step in range(1,STEPS+1):
        ix=torch.cat([group[torch.randint(len(group),(2,),generator=rng)] for group in banks])
        links=torch.cat([group[torch.randint(len(group),(1,),generator=rng)] for group in pairs])
        views=triplets[torch.randint(len(triplets),(8,),generator=rng)]
        paired_views=triplets[torch.randint(len(triplets),(4,),generator=rng)]
        signature.update(ix.numpy().tobytes()+links.numpy().tobytes()+views.numpy().tobytes()+paired_views.numpy().tobytes())
        loss=c.loss(runtime,data,model,norm,ix,views,True)+auxiliary(runtime,model,data,norm,ix,views)
        q,t,_=decode(model,data.tokens[ix[:,None],views],norm)
        loss=loss+mix.seat.anchor(mix.seat.estimate(reg,data,q,t,ix),labels[ix])
        loss=loss+foot_loss(data,q,t,ix,soles,foot_labels,sides,use_height)
        loss=loss+pair_loss(runtime,model,norm,data,links,paired_views,soles,foot_labels,use_pair)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.lower.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if step%50==0:
            rows=c.evaluate(runtime,model.eval(),norm,val,val.neutral)
            result={}
            for kind in ("bench","bed"):
                ids=[i for i,r in enumerate(val.items) if i>=old_len and r["row"]["kind"]==kind]
                result[kind]=summary([rows[i] for i in ids],[val.items[i] for i in ids],val.support)
            record=dict(step=step,loss=float(loss.detach()),target=result,
                        old=summary(rows[:old_len],val.items[:old_len],val.support))
            history.append(record)
            if best is None or rank(record)<rank(best):
                best=record
                torch.save(model.lower.state_dict(),path)
            model.lower.train()
            print(mode,seed,step,[(k,x["all_requirements"],x["lift_correct"],round(x["raised_height_mae_mm"],2))
                                  for k,x in result.items()],flush=True)
    row=dict(**best,history=history,seed=seed,initial_sha256=begin[0][seed]["sha256"],
             schedule=signature.hexdigest(),path=path.relative_to(HERE).as_posix(),sha256=digest(path))
    write(folder/"training.json",row)
    return row


def run():
    ct=perf_counter()
    previous=MIX/"results/selection.json"
    old=read(previous)
    locator_path=mix.seat.follow.EVIDENCE/"results/locator_selection.json"
    assert digest(locator_path)==old["locator_sha256"]
    locator=load_locator(read(locator_path))
    runtime,source,norm=model_inputs()
    files=[capture(runtime,locator,root,phase) for root,phase in ((BENCH,"train"),(HEIGHT,"train"),(HEIGHT,"val"),
                                                                 (MIX,"train"),(MIX,"val"))]
    receipt={key:stamp for _,crops,_ in files for key,stamp in crops.receipt.items()}
    assert receipt==old["receipt"]
    bench,height,old_val,added,new_val=(conditioned(d,o["trained_locator"]) for d,_,o in files)
    before=archive.merged(bench,height)
    data=wrapped(archive.merged(before,added),runtime,False,True)
    val=archive.merged(old_val,new_val)
    val.neutral=old_val.neutral|new_val.neutral
    val.support=old_val.support|new_val.support
    offset=len(before.items)
    def kind_at(i,kind):
        return data.items[int(i)]["row"]["kind"]==kind
    banks=[torch.arange(len(bench.items)),torch.arange(len(bench.items),offset)]
    banks += [torch.tensor([i for i in range(offset,len(data.items)) if kind_at(i,kind)]) for kind in ("bench","bed")]
    new_links=directed_pairs(added)+offset
    pairs=[directed_pairs(bench),directed_pairs(height)+len(bench.items)]
    pairs += [torch.stack([ab for ab in new_links if kind_at(ab[0],kind)]) for kind in ("bench","bed")]
    assert [len(g) for g in banks]==[120,144,48,48] and [len(g) for g in pairs]==[48,72,24,24]
    geometry=mix.seat.target_positions(runtime,data)
    floor=mix.floor_targets(runtime,data)
    begin=beginnings()
    print("normal banks",list(map(len,banks)),"matched pair banks",list(map(len,pairs)),flush=True)
    results={}
    for mode in MODES:
        rows=[trial(runtime,source,norm,seed,begin,data,banks,pairs,val,len(old_val.items),geometry,floor,mode) for seed in begin[0]]
        results[mode]=dict(trials=rows,representative=sorted(rows,key=rank)[1])
    assert all(len({x["schedule"] for x in group})==1 for group in zip(*(g["trials"] for g in results.values()),strict=True))
    write(RESULTS/"selection.json",dict(modes=results,receipt=receipt,parent_sha256=digest(previous),
          locator_sha256=digest(locator_path),seconds=perf_counter()-ct,
          sealed={n:digest(HERE/n) for n in ("plan.md","build_blind.py","render_blind.py","amplitude_model.py",
                                              "train_amplitude.py","assess_amplitude.py")}))
    print("nine amplitude checkpoints frozen",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
