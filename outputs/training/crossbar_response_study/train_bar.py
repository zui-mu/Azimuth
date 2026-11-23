"""Continue three matched seeds with a separate paired-motion supervision arm."""
import argparse
from hashlib import sha256
from time import perf_counter

import torch
from torch.nn import functional as F

from bar_data import RESULTS, HERE, LOCK, engine, parent, matched, training_data
from bar_metrics import measure, ranking, short, summary
from bar_model import MODES, initialize, paired_displacement
from direct_data import TRIPLES
from direct_model import decode, digest, write
from contact_model import CAMERAS
from gradient_model import amplitude, height_loss
from train_height import wrapped, auxiliary
import train_direct as core

STEPS=240


def trial(runtime,source,norm,data,val,pairs,geometry,floor,seed,mode,seal):
    begin=perf_counter()
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+833771)
    model,initial=initialize(runtime,source,norm,seed,mode,seal)
    with torch.no_grad():
        tokens=data.tokens[:2,:3]
        assert model(tokens).shape==(2,69)
        torch.testing.assert_close(model(tokens),model.previous(tokens),atol=0.,rtol=0.)
    opt=torch.optim.AdamW(model.head.parameters(),lr=.00030,weight_decay=.004)
    digits=sha256()
    history,best,losses=[],None,[]
    folder=RESULTS/mode/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    weights,tail=folder/"head.pt",folder/"head_final.pt"
    assert not (folder/"train.json").exists(),folder
    cameras=torch.tensor(TRIPLES)
    trackers,seating=geometry
    for step in range(1,STEPS+1):
        sampled=torch.cat([pairs[tag].flatten()[torch.randint(pairs[tag].numel(),(2,),generator=rng)] for tag in ("near","far")])
        directed=torch.cat([pairs[tag][torch.randint(len(pairs[tag]),(1,),generator=rng)] for tag in ("conflict","far")])
        links=directed.T.flatten()
        image_idx=torch.cat((sampled,links))
        pair_views=cameras[torch.randint(len(cameras),(2,),generator=rng)]
        views=torch.cat((cameras[torch.randint(len(cameras),(4,),generator=rng)],pair_views,pair_views))
        picked=data.tokens[image_idx[:,None],views]
        digits.update(image_idx.numpy().tobytes()+views.numpy().tobytes())
        raw=model(picked)
        emit=lambda _:raw
        q,t,_=decode(emit,picked,norm)
        loss=core.loss(runtime,data,emit,norm,image_idx,views,True)
        loss=loss+auxiliary(runtime,emit,data,norm,image_idx,views)
        seat=amplitude.mix.seat.estimate(trackers,data,q,t,image_idx)
        loss=loss+amplitude.mix.seat.anchor(seat,seating[image_idx])
        loss=loss+amplitude.foot_loss(data,q,t,image_idx,*floor,False)+height_loss(data,q,t,image_idx,floor,False)
        if mode=="shin_pair":
            predicted=core.fk(runtime.body,q[-4:],t[-4:])
            target=paired_displacement(data.joints[links])
            difference=paired_displacement(predicted)
            loss=loss+.65*F.smooth_l1_loss(difference/.035,target/.035,beta=.30)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if step%80==0:
            scored=measure(runtime,model.eval(),norm,val)
            record=dict(step=step, loss=sum(losses)/len(losses), rank=ranking(scored), metrics=short(scored),
                        paired=scored["paired"])
            if best is None or record["rank"]<best["rank"]:
                best=record
                torch.save(model.head.state_dict(),weights)
            history.append(record)
            print(mode,seed,step,record["metrics"],flush=True)
            model.head.train()
            losses.clear()
    torch.save(model.head.state_dict(),tail)
    row=dict(**best,mode=mode,seed=seed,initial_sha256=initial,schedule=digits.hexdigest(),
             history=history,sha256=digest(weights),path=weights.relative_to(HERE).as_posix(),
             final_sha256=digest(tail),final_path=tail.relative_to(HERE).as_posix(),seconds=perf_counter()-begin,
             data_sha256=digest(HERE/"prepared.json"),parent_sha256=digest(LOCK))
    write(folder/"train.json",row)
    return row


def run(seed):
    runtime,source,norm,_=engine()
    seal,_=parent()
    data,val=training_data(runtime)
    pairs=matched(data)
    for batch in pairs.values():
        a,b=batch.unbind(dim=1)
        torch.testing.assert_close(data.tokens[a,:,CAMERAS],data.tokens[b,:,CAMERAS],atol=0.,rtol=0.)
    data=wrapped(data,runtime,False,True)
    geometry=amplitude.mix.seat.target_positions(runtime,data)
    floor=amplitude.mix.floor_targets(runtime,data)
    assert {key:len(batch) for key,batch in pairs.items()}=={"near":144,"conflict":122,"far":144}
    print("same schedule: 288 poses", {k:len(v) for k,v in pairs.items()},flush=True)
    rows=[trial(runtime,source,norm,data,val,pairs,geometry,floor,seed,mode,seal) for mode in MODES]
    assert len({(r["schedule"],r["initial_sha256"]) for r in rows})==1
    print("trained and frozen",seed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",required=True,type=int)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run(args.seed)

