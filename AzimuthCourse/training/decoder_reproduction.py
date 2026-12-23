"""Budgeted SDF-150 -> forward-rail continuation. No Course-6 optimizer state."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3

import torch

from azimuth.contracts import project_root
from azimuth.core.assets import configure_asset_root, asset_path
from azimuth.prediction.unified.runtime import FORWARD_SCHEMA
from training.checkpoints import state_hash
from training.datasets.forward_rail import load, digest, INIT_SHA
from training.decoder_finetune import batch_sampler, _mapping_digest
from training.evaluation.decoder_dev import protect, evaluate, choose
from training.evaluation.decoder_gradients import diagnose, short_probe
from training.losses.target_decoder_loss import training_loss, LOSS
from training.training_budget import attempt, preflight

COURSE = Path(__file__).resolve().parents[1]
STEPS = {"short":12,"formal":240,"recovery":2}


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    path.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2),encoding="utf8")


def table(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(obj):
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            h.update(str((x.dtype,x.shape)).encode())
            h.update(x.detach().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):
                visit(k)
                visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode()+b"\0")
    visit(obj)
    return h.hexdigest()


def sources():
    files = [COURSE/"main.py",COURSE/"configs/training/target_decoder.yaml",COURSE/"configs/unified_manifest.json"]
    for folder in ("src","training","tests"):
        files.extend(sorted((COURSE/folder).rglob("*.py")))
    return {p.relative_to(COURSE).as_posix():digest(p) for p in files}


def optimizer_for(model,cfg):
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(cfg["decoder_steps"]),eta_min=cfg["min_lr"])


def update_inputs(res,batch,noise,opt,cfg):
    model = res.decoder.train()
    opt.zero_grad(set_to_none=True)
    before = fingerprint(noise.get_state())
    hook = model.register_forward_hook(lambda _,args,result:protect(args,result))
    try:
        loss,parts = training_loss(model,res,batch,noise,loss_weights=cfg["loss_weights"])
    finally:
        hook.remove()
    if not all(torch.isfinite(x) for x in (loss,*(parts[k] for k in LOSS))):
        raise ValueError("Nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"],error_if_nonfinite=True)
    return dict(loss=loss.item(),grad_norm=norm.item(),lr=opt.param_groups[0]["lr"],
                grad_digest=fingerprint([p.grad for p in model.parameters()]),
                noise_before=before,noise_after=fingerprint(noise.get_state()),
                ids=[e["item"]["row"].id for e in batch],
                **{k:parts[k].item() for k in LOSS},
                **{"weighted_"+k:parts[k].item()*w for k,w in LOSS.items()})


def pack(model,opt,scheduler,step,rng,noise,identity,cfg,phase):
    return dict(schema="course83_training_v1",step=step,phase=phase,identity=identity,config=cfg,
                decoder=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                python=random.getstate(),sampler=rng.getstate(),torch_rng=torch.get_rng_state(),
                noise=noise.get_state(),real_updates=step)


def reload_state(path,identity):
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state["identity"]!=identity or state["real_updates"]!=state["step"]:
        raise ValueError("Checkpoint provenance mismatch")
    return state


def committed(folder,phase):
    with sqlite3.connect((folder.parent/".course-updates.sqlite").as_uri()+"?mode=ro",uri=True) as db:
        return db.execute("SELECT COALESCE(SUM(committed_updates),0) FROM attempts WHERE run_id=? AND phase=?",
                          (folder.name,phase)).fetchone()[0]


def verify_short(doc,identity,count,pt):
    keys = {"complete","weights_changed","protected","gradients","reload","bounded","tests","ledger"}
    if (doc["phase"]!="short" or doc["identity"]!=identity or doc["steps"]!=12 or count!=12
            or doc["checkpoint"]!=digest(pt) or set(doc["checks"])!=keys
            or not all(x is True for x in doc["checks"].values()) or doc["technical_pass"] is not True):
        raise ValueError("Invalid short evidence")
    cp = reload_state(pt,identity)
    if cp["step"]!=12 or cp["phase"]!="short":
        raise ValueError("Wrong short state")


def write_failure(folder,phase,error):
    save(folder/(phase+"_failure.json"),dict(phase=phase,reason=repr(error),pid=os.getpid()))


def fit(phase,res,train,dev,frozen,cfg,protocol,identity,deadline):
    d = protocol.parent
    out = d/phase
    from training.decoder_preparation import verify_preflight
    preflight("decoder",protocol,out,digest=identity["protocol"])
    verify_preflight(protocol, read(protocol), identity)
    if phase=="formal":
        verify_short(read(d/"short/receipt.json"),identity,committed(d,"short"),d/"short/step12.pt")
    if phase=="recovery" and committed(d,"formal")!=240:
        raise ValueError("Missing formal run")
    out.mkdir()
    seed = cfg["seed"]
    model = res.decoder
    original = state_hash(model.state_dict())
    frozen_state = fingerprint(dict(model.named_buffers()))
    opt,sched = optimizer_for(model,cfg)
    start = 12 if phase=="recovery" else 0
    n = STEPS[phase]
    random.seed(seed)
    rng = random.Random(seed)
    noise = torch.Generator().manual_seed(seed+1)
    sampler = batch_sampler(train,rng)
    logs,history = [],[]
    if start:
        file = d/"formal/step12.pt"
        if digest(file)!=read(d/"formal/receipt.json")["step12"]:
            raise ValueError("Formal resume state changed")
        cp = reload_state(file,identity)
        if cp["step"]!=12 or cp["phase"]!="formal":
            raise ValueError("Recovery requires formal step12")
        model.load_state_dict(cp["decoder"])
        opt.load_state_dict(cp["optimizer"])
        sched.load_state_dict(cp["scheduler"])
        for _ in range(start):
            next(sampler)
        if rng.getstate()!=cp["sampler"]:
            raise ValueError("Sampler sequence changed")
        random.setstate(cp["python"])
        torch.set_rng_state(cp["torch_rng"])
        noise.set_state(cp["noise"])
    if phase=="short":
        initial = evaluate(res,dev,frozen)
        save(out/"development_0.json",initial)
    with attempt("decoder",protocol,out,phase,n,digest=identity["protocol"],
                 required={"short":254,"formal":242,"recovery":2}[phase]) as update:
        with (out/"history.jsonl").open("x",encoding="utf8") as log:
            for step in range(start+1,start+n+1):
                if datetime.now(timezone.utc)>=deadline:
                    raise TimeoutError("Training deadline")
                row = update_inputs(res,next(sampler),noise,opt,cfg)
                update(opt)
                sched.step()
                if not all(p.isfinite().all() for p in model.parameters()):
                    raise ValueError("Nonfinite parameter")
                row.update(step=step,next_lr=sched.get_last_lr()[0],model=state_hash(model.state_dict()),
                           optimizer=fingerprint(opt.state_dict()),scheduler=fingerprint(sched.state_dict()))
                logs.append(row)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                if step==1 or step%12==0:
                    print(phase,step,row["loss"],row["grad_norm"],flush=True)
                if step==12 or step in cfg["decoder_steps"]:
                    cp = pack(model,opt,sched,step,rng,noise,identity,cfg,phase)
                    path = out/f"step{step}.pt"
                    torch.save(cp,path)
                    check = reload_state(path,identity)
                    if fingerprint(cp)!=fingerprint(check):
                        raise ValueError("Reload drift")
                    if phase=="formal" and step==12:
                        continue
                    result = evaluate(res,dev,frozen)
                    score = out/f"development_{step}.json"
                    save(score,result)
                    history.append(dict(step=step,sha256=digest(path),evaluation=digest(score),
                                        **{k:result[k] for k in ("summary","gates","passed","rank","dev_loss")}))
                    save(out/"history.json",history)
                    print("dev",step,result["rank"],result["passed"],flush=True)
    count = committed(d,phase)
    protected = frozen_state==fingerprint(dict(model.named_buffers()))
    if count!=n or not protected:
        raise ValueError("Ledger or buffer mismatch")
    receipt = dict(identity=identity,phase=phase,steps=count,pid=os.getpid(),protected=protected)
    if phase=="short":
        changed = original!=state_hash(model.state_dict())
        model.load_state_dict(check["decoder"])
        exact = evaluate(res,dev,frozen)==read(score)
        probe = short_probe(res,train,seed,frozen["short"])
        bounded = all(x["rail_max"]<=frozen["maximum"]+.00001 and
                      x["rail_median"]<=frozen["teacher"]["rail_avoidance_median_max_mm"] for x in (initial,result))
        checks = dict(complete=len(logs)==12,weights_changed=changed,protected=protected,
                      gradients=probe["passed"] and max(r["grad_norm"] for r in logs)>0,
                      reload=exact,bounded=bounded,tests=verify_preflight(protocol, read(protocol), identity),ledger=count==12)
        receipt.update(checks=checks,technical_pass=all(checks.values()),checkpoint=digest(path),probe=probe)
    elif phase=="formal":
        best = choose(history, read(protocol).get("allow_last", False))
        receipt.update(selected=best["step"] if best else "NO_ELIGIBLE_CHECKPOINT",
                       step12=digest(out/"step12.pt"),history=digest(out/"history.json"))
        table(d/"training_curves.csv",logs)
    else:
        ref = [json.loads(line) for line in (d/"formal/history.jsonl").read_text().splitlines()][12:14]
        receipt.update(exact=logs==ref,comparison=[{k:a[k]==b[k] for k in a} for a,b in zip(logs,ref,strict=True)])
    save(out/"receipt.json",receipt)
    if not receipt.get("technical_pass",True) or not receipt.get("exact",True):
        raise ValueError("Failed phase checks")
    print(phase,count,receipt.get("selected","PASS"),flush=True)


def review(d,res,dev,frozen,identity,cfg,allow_last):
    out = d/"formal"
    rec = read(out/"receipt.json")
    history = read(out/"history.json")
    if (rec["identity"]!=identity or rec["steps"]!=240 or digest(out/"history.json")!=rec["history"]
            or [x["step"] for x in history]!=cfg["decoder_steps"]):
        raise ValueError("Incomplete formal history")
    selected = choose(history, allow_last)
    if selected is None:
        save(d/"checkpoint_selection.json",dict(status="NO_ELIGIBLE_CHECKPOINT",history=history))
        return
    if selected["step"]!=rec["selected"]:
        raise ValueError("Changed selection")
    target = d/"checkpoints"
    target.mkdir(exist_ok=False)
    artifacts = {}
    for k in [0,12,*cfg["decoder_steps"]]:
        if k:
            path = out/f"step{k}.pt"
            cp = reload_state(path,identity)
            if cp["phase"]!="formal" or cp["step"]!=k:
                raise ValueError("Wrong step")
            res.decoder.load_state_dict(cp["decoder"])
            expected = rec["step12"] if k==12 else next(x["sha256"] for x in history if x["step"]==k)
            if expected!=digest(path):
                raise ValueError("Changed formal checkpoint")
        state = res.decoder.state_dict()
        name = target/f"decoder_{k}.pt"
        role = selected["step"]==k
        torch.save(dict(schema=FORWARD_SCHEMA,model="ForwardRailTargets",recipe="forward_rail",
                        arm="forward_rail",step=k,real_updates=k,seed=cfg["seed"],decoder=state,
                        initializer=INIT_SHA,base_checkpoint_sha256=cfg["checkpoint_sha256"],
                        config_sha256=identity["config"],protocol_sha256=identity["protocol"],
                        dataset_manifest_sha256=identity["data"],source_identity=identity["source"],
                        trainable_keys=sorted(dict(res.decoder.named_parameters())),mapping_parameter_count=12391,
                        mapping_parameter_sha256=_mapping_digest(state)),name)
        artifacts[str(k)] = dict(sha256=digest(name),mapping=_mapping_digest(state),eligible=role)
        if k in (0,selected["step"],240):
            save(d/f"gate_{k}.json",evaluate(res,dev,frozen,gate=True))
        if k==selected["step"]:
            score = out/f"development_{k}.json"
            if digest(score)!=selected["evaluation"] or evaluate(res,dev,frozen)!=read(score):
                raise ValueError("Selected evaluation drift")
    save(d/"checkpoint_selection.json",dict(history=history,selected=selected["step"]))
    save(target/"acceptance.json",dict(schema="course83_review_v1",protocol_sha256=identity["protocol"],
         dataset_manifest_sha256=identity["data"],selected=selected["step"],artifacts=artifacts,reload_exact_48=True,allow_last=allow_last))


def run(phase,protocol,cfg,*,manifest=None,candidate=None,allow_last=False):
    from training.decoder_preparation import draft, freeze, validate_data, verify_assets, receipt
    configure_asset_root(None)
    torch.set_num_interop_threads(1)
    root = project_root()
    protocol = protocol.resolve()
    d = protocol.parent
    experiments = root/"outputs"/"experiments"
    # A nested scratch run is only valid for non-training phases.
    if (d.parent != experiments and
            (d.parent.parent != experiments or phase not in {"draft","prepare","diagnose","score-existing","attest"})):
        raise ValueError("Use an experiment directory")
    if phase=="draft":
        if protocol.exists() or protocol.name in {"scoped.pt","dataset.json","authorization.json","probe.json",
                                                   "preflight.json","probe.pt","existing_evaluation.json","frozen.json"}:
            raise FileExistsError(protocol)
        draft(protocol, manifest, cfg, allow_last)
        return 0
    spec = read(protocol)
    if (d.name!=spec["run_id"] or spec["model_name"]!="decoder"
            or spec["status"] not in ("DRAFT","FROZEN")
            or (spec["status"]!="FROZEN" and phase not in ("prepare","freeze","diagnose","attest","score-existing"))
            or type(spec["allow_last"]) is not bool
            or spec["config"]!=cfg or spec["source"]!=sources() or cfg["loss_weights"]!=LOSS
            or list(cfg["loss_weights"])!=list(LOSS) or spec["schedule"]!=dict(STEPS, max_real_updates=sum(STEPS.values()), seed=cfg["seed"])):
        raise ValueError("Frozen contract changed")
    paths = verify_assets(spec["assets"])
    cache = d/"scoped.pt"
    validate_data(d, spec)
    if phase=="freeze":
        freeze(protocol, spec)
        return 0
    if phase=="prepare":
        print("Verified prepared data",cache)
        return 0
    identity = dict(protocol=digest(protocol),config=digest(COURSE/"configs/training/target_decoder.yaml"),
                    source=fingerprint(spec["source"]),data=digest(paths["manifest"]),cache=digest(cache),
                    initializer=INIT_SHA)
    if phase=="attest":
        proof = receipt(protocol, spec, identity)
        if (d/"preflight.json").exists():
            raise FileExistsError("Existing preflight")
        save(d/"preflight.json", proof)
        return 0
    frozen = read(paths["lower"])
    res,train,dev = load(cfg,paths["init"],cache,root)
    if phase=="diagnose":
        if any((d/key).exists() for key in ("probe.json","probe.pt","probe.csv","gradient_probe.csv")):
            raise FileExistsError("Use a new run for a new diagnostic")
        model = res.decoder
        opt,sched = optimizer_for(model,cfg)
        rng = random.Random(cfg["seed"])
        noise = torch.Generator().manual_seed(cfg["seed"]+1)
        row = update_inputs(res,next(batch_sampler(train,rng)),noise,opt,cfg)
        path = d/"probe.pt"
        cp = pack(model,opt,sched,0,rng,noise,identity,cfg,"probe")
        torch.save(cp,path)
        if fingerprint(cp)!=fingerprint(reload_state(path,identity)):
            raise ValueError("Probe round trip")
        save(d/"probe.json",row)
        table(d/"probe.csv",[row])
        print(row["loss"],row["grad_norm"],flush=True)
        table(d/"gradient_probe.csv",diagnose(res,train,cfg["seed"]))
    elif phase=="score-existing":
        from azimuth.prediction.unified.runtime import load_candidate_decoder
        base = asset_path("unified.decoder_30")
        state, meta = load_candidate_decoder(candidate, torch.load(base, map_location="cpu",
            weights_only=True)["decoder"], base_sha256=digest(base))
        output = d/"existing_evaluation.json"
        if output.exists():
            raise FileExistsError(output)
        res.decoder.load_state_dict(state, strict=True)
        save(output, dict(model=meta, identity=identity, updates=0, result=evaluate(res,dev,frozen)))
    elif phase=="evaluate":
        review(d,res,dev,frozen,identity,cfg,spec.get("allow_last", False))
    else:
        try:
            fit(phase,res,train,dev,frozen,cfg,protocol,identity,datetime.fromisoformat(spec["training_deadline"]))
        except Exception as exc:
            write_failure(d,phase,exc)
            raise
    return 0
