"""Sealable development replay. Invoke predict and score as separate processes."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch

from azimuth.bundle import resolve_bundle
from azimuth.contracts import project_root, validate_output_path
from azimuth.core.assets import configure_asset_root, asset_path, unified_asset_files
from azimuth.prediction.unified.runtime import UnifiedV1, parameters
from azimuth.prediction.unified.frontend import Frontend
from azimuth.prediction.unified._core.local_calibration import ResidualModel
from azimuth.prediction.unified._core.contact_data import read_triplet, load_inputs
from azimuth.solver.policy import resolve_policy
from azimuth.solver.refiner.geometry_refiner import GeometryRefiner
from azimuth.solver.refiner.visual_fidelity import visual_fidelity
from training.decoder_reproduction import table, read
from training.datasets.forward_rail import digest as sha


def evidence_digest(evidence):
    h=hashlib.sha256()
    for k,v in sorted(evidence.items()):
        a=v.detach().cpu().numpy().astype(np.float32 if v.dtype==torch.float32 else np.bool_)
        h.update(k.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def arr(x):return x.detach().cpu().numpy().copy()
def clean(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,(np.ndarray,torch.Tensor)):return v.tolist()
    raise TypeError(str(type(v)))
def emit(p,x):p.write_text(json.dumps(x,default=clean,allow_nan=False),encoding='utf8')


def predict(manifest, bundle, out):
    files = read(manifest)
    if len(files) != 48 or len({row["sha256"] for row in files}) != 48:
        raise ValueError("Expected the complete development roster")
    paths = resolve_bundle(bundle) if bundle else {}
    fe = Frontend(unified_asset_files(), read(asset_path("unified.config"))["keypoint_confidence_min"],
                  local_checkpoint=paths.pop("local_checkpoint", None))
    model = UnifiedV1(**paths).eval().requires_grad_(False)
    identity = dict(local=fe.local_checkpoint_identity, regression=model.regression_checkpoint_identity,
                    gate=model.gate_checkpoint_identity, decoder=model.decoder_checkpoint_identity)
    if bundle and any(identity[k]["sha256"] != v["sha256"] for k,v in read(bundle)["models"].items()):
        raise ValueError("Loaded weights differ from request")
    out.mkdir(parents=True, exist_ok=False)
    policy = resolve_policy("obstacle_v5")
    trace = {}
    seen = []

    def record(module, inputs, result):
        if isinstance(module, ResidualModel):
            prior = inputs[0]["baseline"]
            trace["local"] = dict(features=inputs[0]["x"], prior=prior,
                                  correction={k:v-prior[k] for k,v in result.items()})
        elif module is model.regress:
            pose, t = parameters(result[0], module.checkpoint_stats())
            trace["regression"] = dict(pose=pose, translation=t, joints=model.body(pose[0], t[0])[1])
        elif module is model.decoder.mapping:
            seen.append(result[0].tolist())

    with torch.nn.modules.module.register_module_forward_hook(record):
        for i,item in enumerate(files):
            trace.clear()
            seen.clear()
            p = (project_root()/item["path"]).resolve()
            if not p.is_relative_to(project_root()) or sha(p) != item["sha256"]:
                raise ValueError("Observation identity mismatch")
            t = time.perf_counter()
            rec = torch.load(p, weights_only=True, map_location="cpu")
            meta = rec["meta"]
            tr = read_triplet(meta["views"],meta["furniture"],camera_ids=meta["camera_ids"])
            images,cams = load_inputs(tr)
            ev,_ = fe.calibrate(tr,rec["observations"])
            cnt = len(model.decoder_stage_records)
            with torch.inference_mode():
                before = model.predict_tensors(images,cams,tr.asset,ev)
                middle = time.perf_counter()
                after = GeometryRefiner(model).refine(before,tr.asset,ev,policy=policy,
                                                      visual_context=rec["visual_context"])
            elapsed = time.perf_counter()-t
            info = after["refiner_trace"]
            records = model.decoder_stage_records[cnt:]
            counts = [fe.local_invocation_count, model.regress_invocation_count, model.gate_invocation_count]
            if (counts != [i+1]*3 or len(seen)!=len(records) or len(trace)!=2 or
                    any(x["decoder_checkpoint_sha256"] != identity["decoder"]["sha256"] or
                        x["mapping_output_7d"] != y for x,y in zip(records,seen))):
                raise ValueError("Incomplete execution trace")
            q = {stage+"_"+key:arr(pred[key]) for stage,pred in [("pre",before),("post",after)]
                 for key in ["joints","vertices","translation","pose"]}
            if not all(np.isfinite(x).all() for x in q.values()):
                raise ValueError("Nonfinite output")
            base = out/f"{i:03d}"
            np.savez(base.with_suffix(".npz"),**q)
            metrics = {s:visual_fidelity(q[s+"_joints"],q[s+"_vertices"],model,rec["visual_context"])
                       for s in ("pre","post")}
            emit(base.with_suffix(".json"), dict(index=i,case=meta["case"],cache=item["sha256"],
                 inputs=hashlib.sha256(images.numpy().tobytes()+cams.numpy().tobytes()+
                                       json.dumps(tr.asset,sort_keys=True).encode()).hexdigest(),
                 evidence_sha256=evidence_digest(ev), probabilities={s:before["trace"]["gate"]["sides"][s]["probabilities"]
                                                                    for s in ("left","right")},
                 frozen_hand_route=info["frozen_hand_route"],applied_route=info["applied_route"],
                 chosen=info["chosen"],fallback=info.get("fallback_reason"),calls=records,
                 cumulative_counts=counts, seconds=elapsed,initial_s=middle-t,solver_s=elapsed-(middle-t),
                 visual=metrics, **trace))
            print(i,info["chosen"],len(records),flush=True)
    emit(out/"seal.json",dict(models=identity,manifest=sha(manifest),bundle=sha(bundle) if bundle else None,
         files={p.name:sha(p) for p in sorted(out.iterdir())}))


def measure(out, cache, target):
    from training.datasets.target_decoder_dataset import deserialize_entries
    from training.evaluation.decoder_dev import score, groups
    from training.evaluation.regression_dev import make_context
    from azimuth.core.collision import triangle_box_hits
    seal = read(out/"seal.json")
    if set(seal["files"])!={f"{i:03d}.{ext}" for i in range(48) for ext in ("npz","json")}:
        raise ValueError("Incomplete prediction set")
    for name,digest in seal["files"].items():
        if sha(out/name)!=digest:
            raise ValueError("Changed prediction")
    dev = deserialize_entries(torch.load(cache,weights_only=True)["validation"])
    if len(dev) != 48:
        raise ValueError("Incomplete references")
    target.mkdir(parents=True,exist_ok=False)
    R = project_root()
    D = target
    label = "candidate" if seal["bundle"] else "official"
    model=UnifiedV1().eval()
    ctx=make_context(model.body,model.regions)
    faces=np.concatenate([ctx.body_faces[s+'_forearm'] for s in ('left','right')])
    assets={r:read(R/r) for r in {e['item']['row'].furniture for e in dev}}
    res=SimpleNamespace(body=model.body,assets=assets)
    rows=[];summary={}
    for stage in ['pre','post']:
        sub=[]
        for i,e in enumerate(dev):
            base = out/f"{i:03d}"
            a = read(base.with_suffix(".json"))
            r=e['item']['row']
            if a["case"] != r.id: raise ValueError("Case mismatch")
            with np.load(base.with_suffix('.npz')) as z:
                v,j=[z[stage+'_'+f] for f in ['vertices','joints']]
            s=score(e,ctx,res,v,j)
            sub.append(s)
            hb=s['score']['hands'][r.hand_side]
            geo=s['score']['geometry']
            fore=sum(triangle_box_hits(v[faces],box['min'],box['max']) for box in assets[r.furniture]['collision_boxes'] if 'armrest' in box['name'])
            palm=sorted(p['rail_distance_mm'] if r.hand_state=='rail' else p['thigh_distance_mm'] for p in hb['patches'].values())[1] if r.hand_state!='hover' else None
            row={k:s[k] for k in ['strict','action','feet_correct','hands','collision_free','body_clear','armrest_intersections','forearm_torso']}
            row.update(arm=label, stage=stage, index=i, id=r.id, group=r.hand_state,
                       mapping_calls=len(a["calls"]), mpjpe22_mm=s["score"]["mpjpe_mm"],
                       forearm_rail_faces=fore, palm_mm=palm, ground_mm=geo["ground_penetration_mm"],
                       cad_mm=geo["maximum_sampled_penetration_mm"],
                       robust_px=a["visual"][stage].get("robust_mean_px"), chosen=a["chosen"],
                       fallback=a["fallback"], first_s=a["initial_s"], solver_s=a["solver_s"],
                       total_s=a["seconds"], route=a["frozen_hand_route"], applied=a["applied_route"])
            row.update({name:s['error_mm'][n] for n,name in [(20,'lw'),(21,'rw'),(18,'le'),(19,'re'),(7,'la'),(8,'ra')]})
            rows.append(row)
            if i%12==11:print(label,stage,i,flush=True)
        emit(D/f'scores_{label}_{stage}.json',sub)
        rr=rows[-len(dev):]
        g=groups(sub)
        g['means']={k:mean(data) if (data:=[x[k] for x in rr if x[k] is not None]) else None for k in ['mpjpe22_mm','lw','rw','le','re','la','ra','palm_mm','robust_px','first_s','solver_s','total_s']}
        g['forearm_rail']=sum(x['forearm_rail_faces']>0 for x in rr)
        g['reverted']=sum(x['chosen']=='v1' for x in rr)
        g['calls']=sum(x['mapping_calls'] for x in rr)
        g['unique']=len({e['item']['row'].pose_sha256 for e in dev})
        g['families']=len({e['item']['row'].family for e in dev})
        g['furniture']=len(assets)
        summary[label+'_'+stage]=g
        print(label,stage,g['all'],flush=True)
    table(D/'joint_inference_results.csv',rows)
    emit(D/'joint_inference_summary.json',summary)

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("predict")
    p.add_argument("observations", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model-bundle", type=Path)
    s = sub.add_parser("score")
    s.add_argument("sealed", type=Path)
    s.add_argument("cache", type=Path)
    s.add_argument("output", type=Path)
    args = parser.parse_args()
    configure_asset_root(None)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    validate_output_path(args.output)
    if args.phase == "predict":
        predict(args.observations, args.model_bundle, args.output)
    else:
        measure(args.sealed, args.cache, args.output)


if __name__ == "__main__":
    main()
