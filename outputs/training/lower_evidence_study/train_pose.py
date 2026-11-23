"""Compare evidence quality while training only the same 30-output pose branch."""
from hashlib import sha256
from time import perf_counter

import torch

from evidence_data import BENCH, HEIGHT, HERE, digest, read
from pose_evidence import MODES, RESULTS, EvidencePose, conditioned, dataset, load_locator, source_base, archive
from direct_data import TRIPLES
from direct_model import model_inputs, write
from train_height import auxiliary, wrapped
import train_direct as c

STEPS = 250
HEIGHTS = (400,435,470)


def rank(stats):
    values = [g["match_contact"] for g in stats["height"].values()]
    physical = [g["physical"] for g in stats["height"].values()]
    return (-min(values),-sum(values),-sum(physical),stats["all"]["joint_mm"])


def trial(runtime,source,normal,entry,train,old_count,val,neutral,mode):
    seed = entry["seed"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+67300)
    model = EvidencePose(source_base(source,entry))
    optimizer = torch.optim.AdamW(model.lower.parameters(),lr=.00024,weight_decay=.004)
    path = RESULTS/mode/f"seed_{seed}"
    path.mkdir(parents=True,exist_ok=True)
    weights = path/"head.pt"
    schedule, log, best = sha256(),[],None
    three = torch.tensor(TRIPLES)
    for step in range(1,STEPS+1):
        indices = torch.cat((torch.randint(old_count,(4,),generator=generator),
                             torch.randint(len(train.items)-old_count,(4,),generator=generator)+old_count))
        views = three[torch.randint(len(three),(8,),generator=generator)]
        schedule.update(indices.numpy().tobytes()+views.numpy().tobytes())
        loss = c.loss(runtime,train,model,normal,indices,views,True)
        loss += auxiliary(runtime,model,train,normal,indices,views)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.lower.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step%50==0:
            rows = c.evaluate(runtime,model.eval(),normal,val,neutral)
            group = {str(h):c.summarize([r for r in rows if r["asset"]==f"bench_height_val_{h}"]) for h in HEIGHTS}
            score = dict(step=step,loss=float(loss.detach()),height=group,all=c.summarize(rows))
            log.append(score)
            if best is None or rank(score)<rank(best):
                best = score
                torch.save(model.lower.state_dict(),weights)
            model.lower.train()
            print(mode,seed,step,[g["match_contact"] for g in group.values()],score["all"]["physical"],flush=True)
    row = dict(**best,seed=seed,history=log,base_sha256=entry["sha256"],schedule=schedule.hexdigest(),
              path=weights.relative_to(HERE).as_posix(),sha256=digest(weights))
    write(path/"training.json",row)
    return row


def run():
    before = perf_counter()
    seal = RESULTS/"locator_selection.json"
    locator_record = read(seal)
    locator = load_locator(locator_record)
    prior = HEIGHT/"results/selection.json"
    bases = read(prior)["modes"]["C_control"]["trials"]
    runtime, source, normals = model_inputs()
    bench, bench_crops, bench_obs = dataset(runtime,locator,BENCH,"train")
    pair, pair_crops, pair_obs = dataset(runtime,locator,HEIGHT,"train")
    val, val_crops, val_obs = dataset(runtime,locator,HEIGHT,"val")
    assert bench_crops.receipt|pair_crops.receipt==locator_record["train_receipt"]
    assert val_crops.receipt==locator_record["val_receipt"]
    for a,b in ((bench,pair),(bench,val),(pair,val)):
        archive.verify_disjoint(a,b)
    print("training triplet groups",len(bench.items)+len(pair.items),"validation groups",len(val.items),flush=True)
    modes = {}
    for mode in MODES:
        left = conditioned(bench,bench_obs[mode])
        right = conditioned(pair,pair_obs[mode])
        train = wrapped(archive.merged(left,right),runtime,False,True)
        test = conditioned(val,val_obs[mode])
        rows = [trial(runtime,source,normals,entry,train,len(left.items),test,val.neutral,mode) for entry in bases]
        modes[mode] = dict(trials=rows,representative=sorted(rows,key=rank)[1])
    for i in range(len(bases)):
        assert len({result["trials"][i]["schedule"] for result in modes.values()})==1
    write(RESULTS/"pose_selection.json",dict(modes=modes,locator_seal=digest(seal),prior_seal=digest(prior),
          receipts=bench_crops.receipt|pair_crops.receipt|val_crops.receipt,
          sealed={name:digest(HERE/name) for name in ("plan.md","build_blind.py","render_blind.py","evidence_data.py",
            "train_locator.py","pose_evidence.py","train_pose.py","evaluate.py")},elapsed_seconds=perf_counter()-before))
    print("nine pose weights frozen",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
