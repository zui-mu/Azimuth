"""Paired 2D and finite-metric training for the opt-in single-table experiment."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from .anchor_metric import METRIC_WEIGHT, OFF_FACE_COST, metric_cost, metric_loss
from .anchor_perception import AnchorHead, GRID
from .anchor_perception_train import (
    SURFACE_COUNT, batches, detect, example, heads, loss_for, quality, read, sha, value, write,
)


SEED = 1701
THRESHOLDS = (.35, .45, .55, .65, .75)
FIELDS = ("local","context","visibility","relation","surface","heat","valid_heat","cost","valid_metric")


def fit_feature(root, row, detection, label, cad, rng=None):
    from .anchor_perception_data import on_surface

    data = example(root, row, detection, label, rng)
    axis = (np.arange(GRID)+.5)/GRID
    cost, mask = [], []
    for i, part in enumerate(label["parts"]):
        surface = part["target_surface"]
        if part["localizable"] and data["valid_heat"][i] and data["candidates"][i, part["surface"]]:
            grids = np.meshgrid(*(data["crop_origin"][i,j]+axis*data["crop_size"][i] for j in range(2)))
            array, valid = metric_cost(row["cad_camera"], np.stack(grids, axis=-1),
                                      on_surface(cad, surface), part["visible_surface_samples_m"])
        else:
            array, valid = np.full((GRID,GRID), OFF_FACE_COST), False
        cost.append(array)
        mask.append(valid)
    data.update(cost=np.asarray(cost, np.float16), valid_metric=np.asarray(mask))
    data["local"] = data["local"].astype(np.float16)
    return data


def cache(root, rows, detections):
    from .p6b_kit import table_inputs

    cad = table_inputs()[1]
    training_rows = [r for r in rows if r["split"] in ("train","validation")]
    labels = {r["id"]: r for split in ("train", "validation")
              for r in read(root/"score"/f"labels-{split}.json")}
    output = root/"features"
    output.mkdir(exist_ok=True)
    eligibility, misses = [], []
    for row in training_rows:
        key = row["id"]
        detected = detections[key]["detection"]
        if detected is None:
            misses.append(key)
            continue
        label = labels[key]
        fields = fit_feature(root,row,detected,label,cad)
        if row["split"] == "train":
            jitter = fit_feature(root,row,detected,label,cad,
                                 np.random.default_rng(row["seed"] + row["slot"]*100001))
            fields.update({name+"_jitter":val for name,val in jitter.items()})
        np.savez_compressed(output/f"{key}.npz",**fields)
        eligibility.append(dict(id=key,view=row["view"],slot=row["slot"],split=row["split"],
                                misregistration_px=label["misregistration_px"],
                                target=[p["localizable"] for p in label["parts"]],
                                usable=fields["valid_metric"].tolist()))
    write(root/"metric-coverage.json",dict(eligibility=eligibility,missing_detections=misses))


def load_batch(root, records, flips, device):
    data = {key:[] for key in FIELDS}
    for row, flip in zip(records, flips, strict=True):
        suffix = "_jitter" if flip else ""
        with np.load(root/"features"/f"{row['id']}.npz", allow_pickle=False) as stored:
            for name in FIELDS:
                data[name].append(stored[name+suffix])
    return {key:torch.as_tensor(np.concatenate(vals),device=device) for key,vals in data.items()}


def configuration(batch):
    return dict(channels=batch["local"].shape[1],context=batch["context"].shape[1],surfaces=SURFACE_COUNT)


def save(model, path, kwargs):
    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},**kwargs),path)


def smoke(root,pairs,config):
    t0 = perf_counter()
    smoke_groups = [p for p in pairs if p[0]["slot"] in (0,6)]
    keys = []
    labels_seen = set()
    for pair in smoke_groups:
        batch = load_batch(root,pair,[False]*2,"cpu")
        newly_seen = set(batch["relation"].tolist()) - labels_seen
        if not keys or newly_seen:
            keys.extend(pair)
            labels_seen.update(newly_seen)
        if len(labels_seen)==3:
            break
    if len(labels_seen)!=3:
        raise ValueError("Smoke requires touch, clear and masked examples from training.")
    batch = load_batch(root,keys,[False]*len(keys),"cuda")
    torch.manual_seed(SEED)
    model = AnchorHead(**config).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4)
    losses = []
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        prediction = heads(model,batch)
        metric = metric_loss(prediction["heat"], batch["cost"], batch["valid_metric"])
        loss = loss_for(prediction,batch) + METRIC_WEIGHT * metric
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if perf_counter()-t0 > 59.:
            break
    model.eval()
    with torch.inference_mode():
        prediction = heads(model,batch)
        metrics = quality([(prediction,batch)],.5)
    path = root/"smoke.pt"
    hash_before = prediction["heat"].cpu()
    save(model,path,dict(config=config))
    restarted = AnchorHead(**config).cuda().eval()
    restarted.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    with torch.inference_mode():
        reload_equal = torch.equal(heads(restarted,batch)["heat"].cpu(),hash_before)
    ok = (np.isfinite(losses).all() and losses[-1]<.7*losses[0] and
          metrics.get("false_attach",0)==0 and metrics.get("accepted_touch",0)>0 and
          metrics["heat_grid_median"] is not None and metrics["heat_grid_median"]<=6 and
          batch["valid_metric"].any().item() and reload_equal)
    write(root/"smoke.json",dict(ok=bool(ok),images=[r["id"] for r in keys],loss=losses,
          metric_masked=int((~batch["valid_metric"]).sum()),metric_valid=int(batch["valid_metric"].sum()),
          reload_equal=reload_equal,quality=metrics,wall_s=perf_counter()-t0,device=torch.cuda.get_device_name()))
    if not ok:
        raise RuntimeError("Paired training smoke failed")


def run(root, rows, steps, pilot):
    if not torch.cuda.is_available():
        raise RuntimeError("The paired runs require the local CUDA device")
    paired = [p for p in batches([r for r in rows if r["split"]=="train"])
              if len(p)==2 and all((root/"features"/f"{r['id']}.npz").is_file() for r in p)]
    val = [r for r in rows if r["split"]=="validation" and (root/"features"/f"{r['id']}.npz").is_file()]
    easy = [p for p in paired if p[0]["slot"]<=1]
    if not paired or not val or not easy:
        raise ValueError("No usable training pairs or independent validation inputs")
    rng = np.random.default_rng(SEED)
    schedule = []
    for step in range(steps):
        bank = easy if step<.30*steps else paired
        bank_id = int(rng.integers(len(bank)))
        pair = bank[bank_id]
        flags = (rng.random(len(pair))<.5).tolist()
        schedule.append((pair,flags))
    plan = [dict(step=i+1,ids=[r["id"] for r in p], jitter=f) for i,(p,f) in enumerate(schedule)]
    write(root/"shared-schedule.json", plan)
    starter = load_batch(root,*schedule[0],"cuda")
    config = configuration(starter)
    smoke(root,paired,config)
    lock = dict(schedule_sha256=sha(root/"shared-schedule.json"),samples_by_group=dict(
                Counter(r["source"] for pair,_ in schedule for r in pair)),steps=steps,
                lr=.0003,seed=SEED,weight_decay=.01,amp="fp16",amp_initial_scale=1024,
                thresholds=THRESHOLDS,pilot=pilot)
    write(root/"train-lock.json",lock)
    for name, factor in (("T1",0.),("T2",METRIC_WEIGHT)):
        target = root/name
        target.mkdir(exist_ok=False)
        torch.manual_seed(SEED)
        model = AnchorHead(**config).cuda()
        save(model,target/"initial.pt",dict(config=config))
        opt = torch.optim.AdamW(model.parameters(),lr=3e-4)
        scaler = torch.amp.GradScaler("cuda", init_scale=lock["amp_initial_scale"])
        best = -np.inf
        steps_done, history = [], []
        scale_retries = 0
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for step,(pair,flags) in enumerate(schedule,1):
            batch = load_batch(root,pair,flags,"cuda")
            for _ in range(8):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    prediction = heads(model,batch)
                    primary = loss_for(prediction,batch)
                    objective = metric_loss(prediction["heat"],batch["cost"],batch["valid_metric"])
                    loss = primary + factor * objective
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale:
                    break
                scale_retries += 1
            else:
                raise RuntimeError(f"FP16 could not complete update {name}/{step}")
            steps_done.append([float(primary.detach()),float(objective.detach()),float(loss.detach())])
            if step % 48 != 0 and step!=steps:
                continue
            model.eval()
            predictions = []
            with torch.inference_mode():
                for i in range(0,len(val),4):
                    data = load_batch(root,val[i:i+4],[False]*len(val[i:i+4]),"cuda")
                    predictions.append((heads(model,data),data))
            picked = max((quality(predictions,x) for x in THRESHOLDS),key=value)
            score = value(picked)
            history.append(dict(step=step,score=score,validation=picked,wall_s=perf_counter()-start,
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(),scale_retries=scale_retries))
            if score>best:
                best=score
                save(model,target/("pilot.pt" if pilot else "best.pt"),
                     dict(config=config,threshold=picked["threshold"],step=step,validation=picked,
                          metric_weight=factor,lock_sha256=sha(root/"train-lock.json")))
            write(target/"validation.json",history)
            write(target/"training-curve.json",steps_done)
            print(name,history[-1],flush=True)
            model.train()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("detect","features","train"))
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--steps",type=int,default=384)
    args=p.parse_args()
    manifest=read(args.root/"runtime/manifest.json")
    if args.command=="detect":
        detect(args.root,manifest["rows"])
    elif args.command=="features":
        cache(args.root,manifest["rows"],read(args.root/"detections.json"))
    else:
        if manifest["complete"] == args.pilot:
            raise ValueError("Use explicit pilot mode for a partial manifest only")
        run(args.root,manifest["rows"],args.steps,args.pilot)


if __name__=="__main__":
    main()
