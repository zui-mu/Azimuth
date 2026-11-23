"""Run the four matched continuations and freeze validation choices before testing."""
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from height_model import HERE, LEG, MODES, ROOT_AND_LEG, ContactLoss, LowerPose, archive, decode, project_joints
from direct_data import ARCHIVE, TRIPLES
from direct_model import digest, loaded, model_inputs, read, write
import train_direct as c

RESULTS = HERE / "results"
HEIGHTS = (400,435,470)
SIZES = {"train":(72,6),"val":(24,3),"blind":(36,3)}
STEPS = 400


def capture(runtime, split):
    old_here, old_sizes = archive.HERE, archive.SIZES
    try:
        archive.HERE, archive.SIZES = HERE, SIZES
        return archive.bench_capture(runtime,split)
    finally:
        archive.HERE, archive.SIZES = old_here, old_sizes


def select(row):
    values = [p["match_contact"] for p in row["height_val"].values()]
    physical = [p["physical"] for p in row["height_val"].values()]
    return (-min(values),-sum(values),-min(physical),-row["old_val"]["match_contact"],
            sum(p["joint_mm"] for p in row["height_val"].values()))


def auxiliary(runtime, model, data, normal, indices, views):
    tokens = data.tokens[indices[:,None],views]
    q,t,_ = decode(model,tokens,normal)
    joints = c.fk(runtime.body,q,t)[:,ROOT_AND_LEG]
    truth = data.joints[indices][:,ROOT_AND_LEG]
    geometry = F.smooth_l1_loss(joints/.10,truth/.10,beta=.2)
    cameras = tokens[...,1170:1186]
    projected,_ = project_joints(joints,cameras)
    target,depth = project_joints(truth,cameras)
    valid = (depth>.05)&((target>=0)&(target<=1)).all(dim=-1)
    loss = F.smooth_l1_loss(projected/.06,target/.06,beta=.3,reduction="none").mean(dim=-1)
    return .40*geometry + .12*(loss*valid).sum()/valid.sum().clamp_min(1)


def wrapped(data,runtime,dense,lower):
    widgets = [ContactLoss(mesh,runtime.body,asset,dense,lower)
               for asset,mesh in zip(data.assets.values(),data.widgets,strict=True)] if dense or lower else data.widgets
    return SimpleNamespace(**dict(vars(data),widgets=widgets))


def trial(runtime,source,normal,start,data,old_count,val,neutrals,mode):
    seed = start["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+4330)
    dense, lower = MODES[mode]
    net = loaded(source,start,"C")
    model = (LowerPose(net) if lower else net).train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00009,weight_decay=.003)
    path = RESULTS / mode / f"seed_{seed}"
    path.mkdir(parents=True,exist_ok=True)
    triplets = torch.tensor(TRIPLES)
    schedule, log, best = sha256(), [], None
    for step in range(1,STEPS+1):
        original = torch.randint(old_count,(4,),generator=rng)
        paired = torch.randint(len(data.items)-old_count,(4,),generator=rng)+old_count
        indices = torch.cat((original,paired))
        views = triplets[torch.randint(len(triplets),(8,),generator=rng)]
        schedule.update(indices.numpy().tobytes()+views.numpy().tobytes())
        loss = c.loss(runtime,data,model,normal,indices,views,True)
        if lower:
            loss = loss + auxiliary(runtime,model,data,normal,indices,views)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
        optimizer.step()
        if step%100==0:
            rows = c.evaluate(runtime,model.eval(),normal,val,neutrals)
            old = [r for r in rows if not r["asset"].startswith("bench_height_")]
            split = {str(height):c.summarize([r for r in rows if r["asset"]==f"bench_height_val_{height}"])
                     for height in HEIGHTS}
            score = dict(step=step,loss=float(loss.detach()),height_val=split,old_val=c.summarize(old))
            if best is None or select(score)<select(best):
                best = score
                torch.save(model.state_dict(),path/"weights.pt")
            log.append(score)
            model.train()
            print(mode,seed,step,[r["match_contact"] for r in split.values()],score["old_val"]["match_contact"],flush=True)
    weights = path/"weights.pt"
    result = dict(**best,history=log,seed=seed,source_sha256=start["sha256"],schedule_sha256=schedule.hexdigest(),
                  path=weights.relative_to(HERE).as_posix(),sha256=digest(weights))
    write(path/"training.json",result)
    return result


def run():
    begin = perf_counter()
    previous = archive.ORIGINAL/"results/selection.json"
    saved = read(previous)
    runtime,source,normal = model_inputs()
    old,old_val = (archive.capture(runtime,phase) for phase in ("train","val"))
    assert (old.receipt|old_val.receipt) == saved["receipt"]
    paired,paired_val = (capture(runtime,phase) for phase in ("train","val"))
    archive.verify_disjoint(paired,paired_val)
    for current in (paired,paired_val):
        for prior in (old,old_val):
            archive.verify_disjoint(current,prior)
    train = archive.merged(old,paired)
    val = archive.merged(old_val,paired_val)
    neutrals = c.neutrals(old_val,ARCHIVE)|paired_val.neutral
    print("training and validation loaded",len(train.items),len(val.items),flush=True)
    results = {}
    for mode,(dense,lower) in MODES.items():
        samples = wrapped(train,runtime,dense,lower)
        trials = [trial(runtime,source,normal,entry,samples,len(old.items),val,neutrals,mode)
                  for entry in saved["results"]["C"]["trials"]]
        results[mode] = dict(trials=trials,representative=sorted(trials,key=select)[1])
    for k in range(3):
        assert len({group["trials"][k]["schedule_sha256"] for group in results.values()})==1
    write(RESULTS/"selection.json",dict(modes=results,source_sha256=digest(previous),elapsed_seconds=perf_counter()-begin,
          train_val_receipt=old.receipt|old_val.receipt|paired.receipt|paired_val.receipt,
          sealed={filename:digest(HERE/filename) for filename in ("plan.md","build_pairs.py","render_pairs.py",
                                                        "height_model.py","train_height.py","assess_height.py")}))
    print("all twelve checkpoints frozen",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
