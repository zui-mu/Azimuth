"""Train one whole-body correction model, with stage-separated development selection."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize, smooth_l1_loss

from azimuth.body import BodyModel, load_pose, axis_angle_to_matrix
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import check_hash, load_supervision
from ..dataset.l5 import resolve, verify_ready_case
from ..geometry.local_targets import DistalMapping
from ..geometry.wholebody import roster
from ..model.wholebody import (FEATURES, LOCAL_RAD, ROOT_RAD, SCHEMA, SHIFT_M, WholeBodyNet,
                               load_model, load_sample, rotation_mask, save_prediction)
from .fit import vertex_sample
from .l5_physics import frozen_scene
from .l5_score import _score_surface


SEED = 1701
STEPS = 600
SAVES = (1,150,300,450,600)
WEIGHTS = dict(pelvis=2.,joints=1.,mesh=1.,distal_position=.45,distal_direction=.12,
               support=.25,free=.12,rotation=.06)


def mapping_for(body):
    from unified_v1.manifest import PACKAGE

    name = "assets/palm_regions.json"
    path = PACKAGE/name
    expected = next(r["sha256"] for r in read_json(PACKAGE/"manifest.json")["files"] if r["path"] == name)
    check_hash(path,expected)
    return DistalMapping(body,read_json(path))


def mapped_sites(mapping,v,j):
    sites = mapping.sites(v,j)
    feet = sites["foot_xyz_m"].reshape(2,2,3)
    return (torch.stack((sites["hand_xyz_m"][0,1:],torch.cat((feet[0],feet[0,:1])),
                         sites["hand_xyz_m"][1,1:],torch.cat((feet[1],feet[1,:1])))),
            torch.stack((sites["palm_normal"][0],normalize(feet[0,1]-feet[0,0],dim=0),
                         sites["palm_normal"][1],normalize(feet[1,1]-feet[1,0],dim=0))))


def finite_nearest(cad,points,surface):
    if surface == "ground":
        return np.column_stack((points[:,:2],np.zeros(len(points)))),np.broadcast_to([0.,0.,1.],points.shape)
    hit = cad.nearest(points,surface)
    return hit.closest_m,hit.normal


def load_target(dataset,case,assets,shared):
    folder = resolve(dataset,case["case_dir"])
    verify_ready_case(case,folder,assets,shared)
    return load_supervision(folder/"scoring/supervision.json",case["pose_id"],case["split"])


def prepare_target(body,mapping,vertices,initial,case,meta,truth,cad):
    q = torch.from_numpy(truth["q"].astype(np.float32))
    joints = torch.from_numpy(truth["joints"].astype(np.float32))
    v = torch.from_numpy(truth["vertices"].astype(np.float32))
    skin,dirs = mapped_sites(mapping,v[mapping.vertex_indices],joints)
    indices = [vertices,mapping.vertex_indices]
    positive,free = [],[]
    foot_hand = ("left_palm","left_sole","right_palm","right_sole")
    for edge in meta["declared_graph"]:
        if edge["role"] != "support":
            continue
        part,surface = edge["body_part"],edge["surface"]
        if part in foot_hand and not initial["distal"][foot_hand.index(part)]:
            continue
        if surface != "ground" and surface not in cad.regions:
            raise ValueError(f"Missing certified support surface: {case['pose_id']} {surface}")
        ids = np.asarray(edge["samples"])
        pts = truth["vertices"][ids]
        closest,normal = finite_nearest(cad,pts,surface)
        distance = np.linalg.norm(pts-closest,axis=1)
        mask = distance <= .01
        if not np.any(mask):
            continue
        chosen = torch.from_numpy(ids[mask])
        indices.append(chosen)
        positive.append((chosen,torch.from_numpy(closest[mask].astype(np.float32)),
                         torch.from_numpy(normal[mask].copy().astype(np.float32))))
    # A clear free part must have multi-view evidence and its corresponding
    # source skin must be well above an actual finite support surface.
    depth_sites = [mapping.palms[0].flatten(),torch.cat(mapping.feet[:2]),
                   mapping.palms[1].flatten(),torch.cat(mapping.feet[2:])]
    declared = {edge["body_part"] for edge in meta["declared_graph"]}
    for i,local in enumerate(depth_sites):
        if foot_hand[i] in declared or not initial["distal"][i]:
            continue
        ids = mapping.vertex_indices[local].unique()
        raw = v[ids].numpy()
        known = []
        for surface in ("ground",*cad.regions):
            near,n = finite_nearest(cad,raw,surface)
            d = raw-near
            height = (d*n).sum(axis=-1)
            tangential = np.linalg.norm(d-height[:,None]*n,axis=-1)
            if height.min() > .045 and height.max() < .25 and n[:,2].min() >= .7 and tangential.max() < .008:
                known.append((float(height.mean()),near,n))
        if known:
            _,near,n = min(known,key=lambda x:x[0])
            free.append((ids,torch.tensor(near,dtype=torch.float32),torch.tensor(n.copy(),dtype=torch.float32)))
    sampled = torch.cat(indices).unique(sorted=True)
    local_ids = lambda ids: torch.searchsorted(sampled,ids)
    mask = rotation_mask(initial["points"],initial["support"],initial["distal"])
    angle = (Rotation.from_rotvec(initial["q"][:22].numpy()).inv()*Rotation.from_rotvec(q[:22].numpy())).magnitude()
    return dict(q=q,joints=joints,vertices=v[vertices],skin=skin,direction=dirs,distal=initial["distal"],mask=mask,
                ids=sampled,surface_indices=local_ids(vertices),distal_indices=local_ids(mapping.vertex_indices),
                positive=[(local_ids(ids),p,n) for ids,p,n in positive],
                free=[(local_ids(ids),p,n) for ids,p,n in free],
                stats=dict(supported_joints=mask.tolist(),angular_error_deg=np.degrees(angle).tolist(),
                           root_outside=bool(mask[0] and angle[0]>ROOT_RAD),
                           local_outside=int(np.sum(mask[1:].numpy() & (angle[1:]>LOCAL_RAD))),
                           absolute_pelvis_reference_m=joints[0].tolist(),
                           support_groups=len(positive),free_groups=len(free),distal=initial["distal"].tolist()))


def masked_mean(values,mask):
    return (values*mask).sum()/mask.sum().clamp_min(1)


def losses(body,mapping,q,t,target):
    sampled,j = body(q,t,vertex_indices=target["ids"])
    skin,dirs = mapped_sites(mapping,sampled[target["distal_indices"]],j)
    support = [smooth_l1_loss(((sampled[ids]-point)*normal).sum(-1)/.02,
                              torch.zeros_like(point[:,0])) for ids,point,normal in target["positive"]]
    free = [((.025-((sampled[ids]-point)*normal).sum(-1)).clamp_min(0.)/.025).square().mean()
            for ids,point,normal in target["free"]]
    zero = sampled.new_zeros(())
    rot = (axis_angle_to_matrix(q[:22])-axis_angle_to_matrix(target["q"][:22])).square().mean((-2,-1))
    return dict(
        pelvis=smooth_l1_loss(j[0]/.05,target["joints"][0]/.05),
        joints=smooth_l1_loss(j/.05,target["joints"]/.05),
        mesh=smooth_l1_loss(sampled[target["surface_indices"]]/.05,target["vertices"]/.05),
        distal_position=masked_mean(smooth_l1_loss(skin/.05,target["skin"]/.05,reduction="none").mean((-2,-1)),target["distal"]),
        distal_direction=masked_mean((dirs-target["direction"]).square().mean(-1),target["distal"]),
        support=torch.stack(support).mean() if support else zero,
        free=torch.stack(free).mean() if free else zero,
        rotation=masked_mean(rot,target["mask"]))


def body_packet(run,batch,case):
    key=case["pose_id"]
    return load_sample(run/"runtime"/key,batch["rows"][key]["runtime_sha256"])


def save_weights(path,net,body,step,receipt,protocol):
    temp = path.with_suffix(".tmp")
    torch.save(dict(schema=SCHEMA,features=FEATURES,parents=list(body.parents),
                    template_sha256=receipt["inputs"]["template_sha256"],detector_sha256=receipt["detector_sha256"],
                    protocol_sha256=sha256(protocol),step=step,state=net.state_dict()),temp)
    temp.replace(path)


def exact_zero(model,body,sample,folder):
    with torch.inference_mode():
        q,t,delta=model(sample)
        v,j=body(q,t)
    assert torch.equal(q,sample["q"]) and torch.equal(t,sample["t"]) and not torch.count_nonzero(delta)
    with np.load(folder/"baseline-mesh.npz",allow_pickle=False) as mesh:
        np.testing.assert_allclose(v.numpy(),mesh["vertices"],rtol=0,atol=1.e-6)
        np.testing.assert_allclose(j.numpy(),mesh["joints"],rtol=0,atol=1.e-6)


def train(dataset, run):
    import subprocess

    started = perf_counter()
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    cases,assets,shared=roster(dataset)
    batch=read_json(run/"batch.json")
    check_hash(dataset/"dataset.json",batch["dataset_sha256"])
    validation=[r for r in cases if r["split"]=="validation"]
    training=[r for r in cases if r["split"]=="train"]
    body=BodyModel(shared["template"])
    mapping=mapping_for(body)
    scenes={k:frozen_scene(a,shared["template"]) for k,a in assets.items() if k in {c["furniture_id"] for c in training}}
    torch.set_num_threads(2)
    net=WholeBodyNet(body.parents).eval()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    vertices=vertex_sample(body,SEED)
    train_input=[]
    targets=[]
    identity=[]
    for c in cases:
        sample,receipt=body_packet(run,batch,c)
        identity.append(receipt)
        exact_zero(net,body,sample,run/"runtime"/c["pose_id"])
        if c["split"]!="train":
            continue
        meta,truth=load_target(dataset,c,assets,shared)
        key=c["furniture_id"]
        cad=_score_surface(c,assets[key],scenes[key][2],meta["declared_graph"])
        target=prepare_target(body,mapping,vertices,sample,c,meta,truth,cad)
        with torch.inference_mode():
            _,j=body(sample["q"],sample["t"],mesh=False)
        target["stats"]["pelvis_outside"]=bool((j[0]-target["joints"][0]).norm()>SHIFT_M)
        train_input.append(sample)
        targets.append(target)
    assert all(r["inputs"]["template_sha256"] == identity[0]["inputs"]["template_sha256"]
               and r["detector_sha256"] == identity[0]["detector_sha256"] for r in identity)
    gate = dict(min_improved=4,min_median_mpjpe55_percent=10.,max_certified_baseline_regressions=0)
    protocol=run/"protocol.json"
    write_json(protocol,dict(dataset_sha256=sha256(dataset/"dataset.json"),seed=SEED,updates=STEPS,
        wall_seconds=7200,batch_size=4,checkpoint_steps=SAVES,weights=WEIGHTS,optimizer="AdamW .0003/.01 CPU FP32",
        runtime_batch_sha256=sha256(run/"batch.json"),feature_names=FEATURES,per_joint_observation_gate=True,
        translation_cap_m=SHIFT_M,root_cap_rad=ROOT_RAD,local_cap_rad=LOCAL_RAD,
        zero_baseline_exact=26,baseline_sha256={c["pose_id"]:batch["rows"][c["pose_id"]]["runtime_sha256"] for c in cases},
        cases={c["pose_id"]:dict(split=c["split"],source_sha256=c["scoring_sha256"],certificate_sha256=c["source_certificate_sha256"]) for c in cases},
        train_supervision={r["pose_id"]:t["stats"] for r,t in zip(training,targets,strict=True)},
        vertices=vertices.tolist(),selection="six-case mean of (pelvis mm / A and absolute 55-joint mm / A); ties earlier step",
        development_gate=gate,p5d=dict(starts=1,iters=8,soft_seconds=30,threads=1,p5f="off"),
        code={str(p):sha256(p) for p in source_files()},
        head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        started_utc=datetime.now(timezone.utc).isoformat()))
    checkpoints=run/"checkpoints"
    checkpoints.mkdir(exist_ok=False)
    rng=np.random.default_rng(SEED)
    paths=[]
    with (run/"updates.jsonl").open("w",encoding="utf-8") as log:
        for step in range(1,STEPS+1):
            if perf_counter()-started>=7200:
                raise TimeoutError("Whole-body candidate exhausted its wall budget")
            net.train()
            ids=rng.choice(len(training),size=4,replace=False).tolist()
            sample={k:torch.stack([train_input[i][k] for i in ids]) for k in FEATURES}
            optimizer.zero_grad(set_to_none=True)
            q,t,_=net(sample)
            terms=[losses(body,mapping,q[j],t[j],targets[i]) for j,i in enumerate(ids)]
            means={k:torch.stack([a[k] for a in terms]).mean() for k in WEIGHTS}
            loss=sum(WEIGHTS[k]*v for k,v in means.items())
            if not loss.isfinite():
                raise ValueError(f"Nonfinite loss at update {step}")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            grads={k:float(getattr(net.residual,k).weight.grad.norm()) for k in ("root","local")}
            optimizer.step()
            if step in SAVES:
                path=checkpoints/f"step-{step:03d}.pt"
                save_weights(path,net,body,step,identity[0],protocol)
                paths.append(path)
            if step==1:
                test,loaded=load_model(path,body,identity[0])
                sample1=train_input[ids[0]]
                save_prediction(test,body,sample1,run/"smoke-prediction")
                q1,t1=load_pose(run/"smoke-prediction/pose.npz")
                assert loaded==1 and all(g>0 and np.isfinite(g) for g in grads.values())
                assert not (np.array_equal(sample1["q"].numpy(),q1) and np.array_equal(sample1["t"].numpy(),t1))
                write_json(run/"smoke.json",dict(status="pass",step=loaded,gradients=grads,
                    weights_sha256=sha256(path),loss=float(loss.detach()),actual_native_pose_changed=True))
            log.write(json.dumps(dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm),
                losses={k:float(v.detach()) for k,v in means.items()},gradients=grads,
                samples=[training[i]["pose_id"] for i in ids],seconds=perf_counter()-started),allow_nan=False)+"\n")
            log.flush()
            if step==1 or step%50==0:
                print("update",step,round(float(loss.detach()),5),flush=True)

    write_json(run/"training.json",dict(status="pass",updates=STEPS,seconds=perf_counter()-started,
        weights={p.name:sha256(p) for p in paths},smoke_sha256=sha256(run/"smoke.json")))
    select(dataset,run)


def source_files():
    package=Path(__file__).resolve().parents[1]
    root=package.parents[1]
    files=[Path(__file__),package/"geometry/wholebody.py",package/"model/wholebody.py",
           package/"model/residual.py",package/"geometry/local_targets.py",package/"training/l5_physics.py",
           package/"training/wholebody_eval.py",root/"code/azimuth/fit.py",root/"code/azimuth/silhouette.py",
           root/"code/azimuth/body.py"]
    return files


def select(dataset,run):
    from shutil import copyfile

    cases,assets,shared=roster(dataset)
    batch=read_json(run/"batch.json")
    protocol=read_json(run/"protocol.json")
    check_hash(dataset/"dataset.json",protocol["dataset_sha256"])
    check_hash(run/"batch.json",protocol["runtime_batch_sha256"])
    validation=[c for c in cases if c["split"]=="validation"]
    body=BodyModel(shared["template"])
    eligible=[]
    for name,h in read_json(run/"training.json")["weights"].items():
        path=run/"checkpoints"/name
        check_hash(path,h)
        outputs={}
        for c in validation:
            sample,receipt=body_packet(run,batch,c)
            model,step=load_model(path,body,receipt)
            dest=run/"selection"/name.removesuffix(".pt")/c["pose_id"]
            save_prediction(model,body,sample,dest)
            outputs[c["pose_id"]]=read_json(dest/"prediction.json")
        eligible.append((path,step,outputs))
    selection=run/"selection"
    write_json(selection/"prediction-seal.json",{p.name:o for p,_,o in eligible})
    labels={c["pose_id"]:load_target(dataset,c,assets,shared)[1]["joints"] for c in validation}
    stats=[]
    for path,step,outputs in eligible:
        scores={}
        for key,r in outputs.items():
            pred=selection/path.stem/key/"geometry.npz"
            check_hash(pred,r["mesh_sha256"])
            with np.load(pred,allow_pickle=False) as p, np.load(run/"runtime"/key/"baseline-mesh.npz",allow_pickle=False) as a:
                b=np.linalg.norm(p["joints"]-labels[key],axis=-1)
                base=np.linalg.norm(a["joints"]-labels[key],axis=-1)
            scores[key]=dict(relative_pelvis=float(b[0]/max(base[0],1.e-6)),
                             relative_mpjpe55=float(b.mean()/max(base.mean(),1.e-6)),
                             absolute_pelvis_mm=float(b[0]*1000),absolute_mpjpe55_mm=float(b.mean()*1000))
        objective=np.mean([(r["relative_pelvis"]+r["relative_mpjpe55"])/2 for r in scores.values()])
        stats.append(dict(step=step,checkpoint=path.name,objective=float(objective),rows=scores))
    winner=min(stats,key=lambda r:(r["objective"],r["step"]))
    copyfile(run/"checkpoints"/winner["checkpoint"],run/"weights.pt")
    write_json(selection/"selection.json",dict(selected=winner,checkpoints=stats,weights_sha256=sha256(run/"weights.pt"),
                                                denominator=6,label_use="development selection after candidate freeze"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","select"))
    parser.add_argument("dataset",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    globals()[args.stage](args.dataset.resolve(),args.run.resolve())


if __name__=="__main__":
    main()

