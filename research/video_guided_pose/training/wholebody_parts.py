"""Train and select one part-contour whole-body candidate using bounded references."""
import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from azimuth.body import BodyModel, MODEL_TO_CHAIR, load_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import check_hash
from ..geometry.wholebody import job_spec, roster
from ..geometry.wholebody_parts import PART_NAMES, compile_parts
from ..model.wholebody import LOCAL_RAD, ROOT_RAD, SHIFT_M, load_sample, save_prediction
from ..model.wholebody_parts import PART_FEATURES, SCHEMA, PartWholeBodyNet, load_part_model
from .fit import vertex_sample
from .l5_physics import frozen_scene
from .l5_score import _score_surface
from .wholebody import exact_zero, load_target, mapping_for
from .wholebody_reference import REF_SETTINGS, make_reference, positions


SEED=1701
SAVES=(0,50,150,300)
FIT_WEIGHTS=dict(position=1.,rotation=.18,root=.45)
GATE=dict(min_improved=4,min_median_mpjpe55_percent=10.,max_certified_baseline_regressions=0)


def seal_baseline(dataset,prior):
    receipt=read_json(prior/"verification.json")
    if receipt["status"]!="pass_pipeline" or receipt["holdout_opened"] or receipt["denominator"]!=6:
        raise ValueError("Expected the sealed 20/6 three-view development baseline")
    for key,p in (("dataset",dataset/"dataset.json"),("protocol",prior/"protocol.json"),
                  ("backend_seal",prior/"evaluation/solution-seal.json")):
        check_hash(p,receipt[key+"_sha256"])
    old=read_json(prior/"protocol.json")
    batch=read_json(prior/"batch.json")
    check_hash(prior/"batch.json",old["runtime_batch_sha256"])
    check_hash(dataset/"dataset.json",batch["dataset_sha256"])
    return batch


def verified_input(dataset,prior,case,assets,shared,batch):
    ident=case["pose_id"]
    source=prior/"runtime"/ident
    sample,receipt=load_sample(source,batch["rows"][ident]["runtime_sha256"])
    if receipt["inputs"]!=job_spec(case,dataset,assets[case["furniture_id"]],shared):
        raise ValueError(f"Prior runtime inputs changed for {ident}")
    for p,h in zip(receipt["empty_rgb"],receipt["empty_sha256"],strict=True):
        check_hash(Path(p),h)
    q,t=load_pose(source/"baseline.npz")
    if not torch.equal(sample["q"],torch.from_numpy(q)) or not torch.equal(sample["t"],torch.from_numpy(t)):
        raise ValueError(f"Prior baseline feature pose mismatch: {ident}")
    return source,sample,receipt


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def weights(path,net,step,body,receipt,protocol):
    temp=path.with_suffix(".tmp")
    torch.save(dict(schema=SCHEMA,features=PART_FEATURES,step=step,
                    parents=list(body.parents),template_sha256=receipt["inputs"]["template_sha256"],
                    detector_sha256=receipt["detector_sha256"],protocol_sha256=sha256(protocol),
                    state=net.state_dict()),temp)
    temp.replace(path)


def sources():
    from ..geometry import wholebody, wholebody_parts
    from ..model import wholebody as model, wholebody_parts as part_model, residual
    from . import wholebody_eval, wholebody_reference, l5_physics
    import azimuth.body
    import azimuth.silhouette

    mods=(wholebody,wholebody_parts,model,part_model,residual,wholebody_eval,wholebody_reference,l5_physics,
          azimuth.body,azimuth.silhouette)
    return {str(p):sha256(p) for p in (Path(__file__),*(Path(m.__file__) for m in mods))}


def targets_loss(body,q,t,rot,sample,target,reference):
    vertices,joints=positions(body,q,t,target)
    blocks=((vertices[target["skin_ids"]],reference["vertices"][target["skin_ids"]],.65),
            (joints[target["joint_ids"]],reference["joints"][target["joint_ids"]],1.))
    pos=sum((w*smooth_l1_loss(a/.04,b/.04) for a,b,w in blocks if len(a)),start=q.new_zeros(()))
    limits=q.new_tensor([ROOT_RAD]+[LOCAL_RAD]*21)[:,None]
    rotation=smooth_l1_loss(rot/limits,reference["rotation"]/limits,reduction="none").sum(-1)
    mask=rotation_mask_for(sample)
    rot_loss=(rotation*mask).sum()/mask.sum().clamp_min(1.)
    translation=(t-sample["t"]) @ q.new_tensor(MODEL_TO_CHAIR).T
    root=smooth_l1_loss(translation/SHIFT_M,reference["shift_m"]/SHIFT_M)
    return dict(position=pos,rotation=rot_loss,root=root)


def rotation_mask_for(sample):
    from ..model.wholebody import rotation_mask

    return rotation_mask(sample["points"],sample["support"],sample["distal"])


def fit(dataset,prior,run):
    started=perf_counter()
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    cases,assets,shared=roster(dataset)
    batch=seal_baseline(dataset,prior)
    body=BodyModel(shared["template"])
    mapping=mapping_for(body)
    train=[c for c in cases if c["split"]=="train"]
    val=[c for c in cases if c["split"]=="validation"]
    scenes={k:frozen_scene(a,shared["template"]) for k,a in assets.items() if k in {c["furniture_id"] for c in train}}
    torch.set_num_threads(2)
    net=PartWholeBodyNet(body.parents).eval()
    stable=vertex_sample(body,SEED)
    inputs={}
    labels={}
    reference_rows=[]
    coverage=[]
    identity=None
    for c in cases:
        ident=c["pose_id"]
        folder,sample,receipt=verified_input(dataset,prior,c,assets,shared,batch)
        if identity is None:
            identity=receipt
        if (receipt["inputs"]["template_sha256"]!=identity["inputs"]["template_sha256"]
                or receipt["detector_sha256"]!=identity["detector_sha256"]):
            raise ValueError("Template or detector does not match the shared feature schema")
        feature_dir=run/"parts"/ident
        if feature_dir.exists():
            previous=read_json(feature_dir/"parts.json")
            check_hash(folder/"runtime.json",previous["runtime_sha256"])
            check_hash(feature_dir/"parts.npz",previous["sha256"])
            with np.load(feature_dir/"parts.npz",allow_pickle=False) as cache:
                parts,visibility=cache["part_contour"],cache["visible"]
        else:
            parts,visibility=compile_parts(body,folder,receipt,feature_dir,overlay=c["split"]=="validation")
        sample["part_contour"]=torch.from_numpy(parts)
        assert parts.shape==(3,5,8) and np.isfinite(parts).all() and parts[...,7].sum()<=15
        exact_zero(net,body,sample,folder)
        inputs[ident]=sample
        row=dict(case=ident,split=c["split"],source_family=c["source_family"],
                 runtime_sha256=sha256(folder/"runtime.json"),baseline_sha256=sha256(folder/"baseline.npz"),
                 part_packet_sha256=sha256(feature_dir/"parts.npz"),part_receipt_sha256=sha256(feature_dir/"parts.json"),
                 valid_parts=parts[...,7].sum(axis=0).astype(int).tolist())
        coverage.append(row)
        if c["split"]=="train":
            meta,truth=load_target(dataset,c,assets,shared)
            key=c["furniture_id"]
            scoring_cad=_score_surface(c,assets[key],scenes[key][2],meta["declared_graph"])
            ref,target,details=make_reference(body,mapping,sample,visibility,c,meta,truth,scoring_cad,stable)
            # Re-decode from the saved preactivation controls in inference mode.
            from ..model.wholebody import bounded_pose

            with torch.inference_mode():
                q,t,_=bounded_pose(sample["q"],sample["t"],ref["raw_root"],ref["raw_rot"],rotation_mask_for(sample))
                v,j=positions(body,q,t,target)
            for a,b in ((q,ref["q"]),(t,ref["t"]),(v,ref["vertices"]),(j,ref["joints"])):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            out=run/"references"/f"{ident}.npz"
            out.parent.mkdir(exist_ok=True)
            np.savez_compressed(out,**{k:v.numpy() for k,v in ref.items()},sampled_ids=target["ids"].numpy())
            details.update(reference_sha256=sha256(out),bounded_forward_exact=True,
                           label_sha256=c["scoring_sha256"],certificate_sha256=c["source_certificate_sha256"])
            labels[ident]=(ref,target)
            reference_rows.append(details)
        print("compiled",ident,row["valid_parts"],flush=True)
    for split in ("train","validation"):
        if not any(sum(r["valid_parts"]) for r in coverage if r["split"]==split):
            raise ValueError(f"No reliable part-level outline for {split}")
    write_json(run/"coverage.json",dict(views=coverage,train_references=reference_rows,parts=PART_NAMES))
    write_csv(run/"coverage.csv",[dict(case=r["case"],part=k,**v,zero_reference=r["zero_reference"],
        root_relocation_flag=r["reroot_flag"],original_pelvis_error_mm=r["original_pelvis_error_mm"],
        reference_root_shift_mm=1000*np.linalg.norm(r["reference_root_shift_m"])) for r in reference_rows for k,v in r["parts"].items()])
    protocol=run/"protocol.json"
    write_json(protocol,dict(schema=SCHEMA,head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        code=sources(),data_sha256=sha256(dataset/"dataset.json"),old_batch_sha256=sha256(prior/"batch.json"),
        old_backend_seal=sha256(prior/"evaluation/solution-seal.json"),coverage_sha256=sha256(run/"coverage.json"),
        seed=SEED,device="CPU FP32 / 2 threads",max_updates=SAVES[-1],saves=SAVES,optimizer="AdamW .0003/.01",
        batch_size=4,train_cases=[r["pose_id"] for r in train],validation_cases=[r["pose_id"] for r in val],
        selection="mean over six of (pelvis ratio + absolute 55-joint ratio)/2, tie earlier step, including zero",
        gate=GATE,weights=FIT_WEIGHTS,reference_settings=REF_SETTINGS,features=PART_FEATURES,
        limits=dict(root_m=SHIFT_M,root_rad=ROOT_RAD,local_rad=LOCAL_RAD),
        physical=dict(starts=1,iterations=8,soft_seconds=30,threads=1,contact_graph="sealed A runtime geometry C"),
        private_opened=False))
    out=run/"checkpoints"
    out.mkdir(exist_ok=False)
    weights(out/"step-000.pt",net,0,body,identity,protocol)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    rng=np.random.default_rng(SEED)
    training_started=perf_counter()
    smoke=None
    with (run/"updates.jsonl").open("w",encoding="utf-8") as stream:
        for step in range(1,SAVES[-1]+1):
            if perf_counter()-training_started>7200:
                raise TimeoutError("Candidate optimization exceeded wall budget")
            picked=[train[i]["pose_id"] for i in rng.choice(len(train),size=4,replace=False)]
            sample={k:torch.stack([inputs[p][k] for p in picked]) for k in PART_FEATURES}
            net.train()
            optimizer.zero_grad(set_to_none=True)
            q,t,rot=net(sample)
            terms=[targets_loss(body,q[i],t[i],rot[i],inputs[p],labels[p][1],labels[p][0])
                   for i,p in enumerate(picked)]
            means={k:torch.stack([row[k] for row in terms]).mean() for k in FIT_WEIGHTS}
            loss=sum(FIT_WEIGHTS[k]*v for k,v in means.items())
            if not loss.isfinite():
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            grads={k:float(getattr(net.residual,k).weight.grad.norm()) for k in ("root","local")}
            optimizer.step()
            if step==1:
                probe=run/"smoke.pt"
                weights(probe,net,step,body,identity,protocol)
                model,loaded=load_part_model(torch.load(probe,map_location="cpu",weights_only=True),body,identity)
                src=inputs[picked[0]]
                save_prediction(model,body,src,run/"smoke-prediction")
                p,t1=load_pose(run/"smoke-prediction/pose.npz")
                assert loaded==1 and all(x>0 for x in grads.values())
                assert not (np.array_equal(p,src["q"]) and np.array_equal(t1,src["t"]))
                smoke=dict(gradients=grads,native_pose_changed=True,weights_sha256=sha256(probe))
                write_json(run/"smoke.json",smoke)
            if step in SAVES:
                weights(out/f"step-{step:03d}.pt",net,step,body,identity,protocol)
                print("update",step,round(float(loss.detach()),6),flush=True)
            stream.write(json.dumps(dict(step=step,samples=picked,loss=float(loss.detach()),gradients=grads,
                means={k:float(v.detach()) for k,v in means.items()},
                seconds=perf_counter()-training_started),allow_nan=False)+"\n")
            stream.flush()
    assert smoke is not None
    write_json(run/"training.json",dict(updates=SAVES[-1],training_seconds=perf_counter()-training_started,
        total_seconds=perf_counter()-started,checkpoint_sha256={p.name:sha256(p) for p in sorted(out.glob("step-*.pt"))}))
    select(dataset,prior,run)


def select(dataset,prior,run):
    cases,assets,shared=roster(dataset)
    batch=seal_baseline(dataset,prior)
    protocol=read_json(run/"protocol.json")
    check_hash(run/"coverage.json",protocol["coverage_sha256"])
    coverage={r["case"]:r for r in read_json(run/"coverage.json")["views"]}
    body=BodyModel(shared["template"])
    validation=[c for c in cases if c["split"]=="validation"]
    cache={}
    for c in validation:
        key=c["pose_id"]
        path,sample,receipt=verified_input(dataset,prior,c,assets,shared,batch)
        parts=run/"parts"/key/"parts.npz"
        check_hash(parts,coverage[key]["part_packet_sha256"])
        with np.load(parts,allow_pickle=False) as archive:
            sample["part_contour"]=torch.from_numpy(archive["part_contour"])
        cache[key]=(sample,receipt,path)
    selection=run/"selection"
    predictions={}
    for name,h in read_json(run/"training.json")["checkpoint_sha256"].items():
        path=run/"checkpoints"/name
        check_hash(path,h)
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["protocol_sha256"]==sha256(run/"protocol.json")
        rows={}
        for key,(sample,receipt,source) in cache.items():
            model,step=load_part_model(state,body,receipt)
            dest=selection/path.stem/key
            save_prediction(model,body,sample,dest)
            if step==0:
                for a,b in zip(load_pose(dest/"pose.npz"),load_pose(source/"baseline.npz"),strict=True):
                    np.testing.assert_array_equal(a,b)
            rows[key]=read_json(dest/"prediction.json")
        predictions[path.stem]=rows
    write_json(selection/"prediction-seal.json",predictions)
    truth={c["pose_id"]:load_target(dataset,c,assets,shared)[1]["joints"] for c in validation}
    ranking=[]
    for step in SAVES:
        name=f"step-{step:03d}"
        rows={}
        for key,receipt in predictions[name].items():
            p=selection/name/key/"geometry.npz"
            check_hash(p,receipt["mesh_sha256"])
            with np.load(p,allow_pickle=False) as mesh, np.load(cache[key][2]/"baseline-mesh.npz",allow_pickle=False) as base:
                a=np.linalg.norm(base["joints"]-truth[key],axis=-1)*1000
                b=np.linalg.norm(mesh["joints"]-truth[key],axis=-1)*1000
            relative=1. if step==0 else float((b[0]/max(a[0],1.e-3)+b.mean()/max(a.mean(),1.e-3))*.5)
            rows[key]=dict(relative=relative,pelvis_mm=float(b[0]),mpjpe55_mm=float(b.mean()),
                           baseline_pelvis_mm=float(a[0]),baseline_mpjpe55_mm=float(a.mean()))
        ranking.append(dict(step=step,score=float(np.mean([x["relative"] for x in rows.values()])),rows=rows))
    best=min(ranking,key=lambda r:(r["score"],r["step"]))
    learned=min(ranking[1:],key=lambda r:(r["score"],r["step"]))
    copyfile(run/"checkpoints"/f"step-{best['step']:03d}.pt",run/"weights.pt")
    copyfile(run/"checkpoints"/f"step-{learned['step']:03d}.pt",run/"learned-weights.pt")
    write_json(selection/"selection.json",dict(selected=best,best_learned=learned,ranking=ranking,denominator=6,
        weights_sha256=sha256(run/"weights.pt"),learned_weights_sha256=sha256(run/"learned-weights.pt"),
        baseline_retained=best["step"]==0))
    print("selected",best["step"],best["score"],"best learned",learned["step"],learned["score"],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("train","select"))
    for name in ("dataset","prior","run"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    torch.set_num_threads(2)
    {"train":fit,"select":select}[args.stage](args.dataset.resolve(),args.prior.resolve(),args.run.resolve())


if __name__=="__main__":
    main()

