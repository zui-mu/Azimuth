"""Freeze single-image predictions before opening table-anchor score assets."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from . import anchor_perception_eval as old
from .anchor_perception import AnchorHead, PARTS, finite_hits
from .anchor_perception_data import edge, on_surface
from .anchor_perception_train import example, read, sha, write


def freeze(root, output, split, checkpoints):
    started = perf_counter()
    manifest = read(root/"runtime/manifest.json")
    if split=="blind" and not manifest["complete"]:
        raise ValueError("The registered blind evaluation requires a complete manifest")
    _, cad, _ = old.table_inputs()
    nets = {}
    for name,path in checkpoints.items():
        record = torch.load(path,map_location="cpu",weights_only=True)
        model = AnchorHead(**record["config"]).eval()
        model.load_state_dict(record["model"])
        nets[name]=(model,record["threshold"])
    detections = read(root/"detections.json")
    rows = []
    for row in manifest["rows"]:
        key = row["id"]
        if (split=="real" and key!="set_01") or (split!="real" and row["split"]!=split):
            continue
        if sha(root/"runtime"/f"{key}.png") != row["rgb_sha256"]:
            raise ValueError(f"Changed RGB: {key}")
        if cad.sha256!=row["cad_sha256"]:
            raise ValueError("Unexpected table geometry")
        if "cad_layers_sha256" in row and sha(root/"runtime"/f"{key}.npz")!=row["cad_layers_sha256"]:
            raise ValueError("Changed CAD projection")
        prediction = read(root/"frozen"/f"{key}.json")
        detected = detections[key]["detection"]
        record = dict(row=row,detection=detected,hmr=prediction,modes={},status="ok")
        if prediction["status"]!="ok" or detected is None:
            record["status"]="missing_frontend"
        else:
            data = example(root,row,detected)
            evidence = old.geometric(cad,row.get("cad_camera",row["camera"]),detected)
            record["modes"]["rule"] = dict(evidence={p:[s,x.tolist(),w] for p,(s,x,w) in evidence.items()})
            for name,(model,threshold) in nets.items():
                evidence, detail = old.automatic(model,data,cad,row.get("cad_camera",row["camera"]),threshold)
                record["modes"][name]=dict(evidence={p:[s,x.tolist(),w] for p,(s,x,w) in evidence.items()},
                                          detail=detail)
        rows.append(record)
    if not rows:
        raise ValueError("No inputs for requested split")
    write(output,dict(scope=split,seconds=perf_counter()-started,
          checkpoint_sha256={key:sha(path) for key,path in checkpoints.items()},rows=rows))


def surface_metrics(part, detail, hit, cad, camera):
    pixels = np.asarray(part["skin_uv"]).reshape(-1,2)
    patch = np.asarray(part["visible_surface_samples_m"]).reshape(-1,3)
    base = np.asarray(detail["crop_origin"])
    cover = sum(((pixels>=base)&(pixels<base+detail["crop_size"])).all(axis=1))
    item = dict(part=part["part"],observed=part["observed"],localizable=part["localizable"],
                accepted=detail["accepted"],match=part["target_surface"]==detail["matched_surface"],
                crop_visible=int(cover),visible=len(pixels),confidence=detail["relation"][0])
    first = np.asarray(detail["pixels"][:1]).reshape(-1,2)
    first_hit = finite_hits(camera,first,on_surface(cad,part["target_surface"]))[0] if len(first) else None
    for key, xy, xyz in (("first",first[0] if len(first) else None,first_hit),
                        ("adopted",old.project(hit[None],camera)[0][0] if hit is not None else None,hit)):
        item[key+"_px"] = float(np.linalg.norm(pixels-xy,axis=1).min()) if xy is not None and len(pixels) else None
        if (xyz is not None and np.isfinite(xyz).all() and len(patch) and item["match"]):
            delta = xyz[:2]-patch[:,:2]
            nearest = delta[np.linalg.norm(delta,axis=1).argmin()]*1000
            item[key+"_xy_mm"] = nearest.tolist()
            item[key+"_mm"] = float(np.linalg.norm(nearest))
    return item


def score(root, frozen, output):
    start = perf_counter()
    receipt = read(frozen)
    real = receipt["scope"]=="real"
    # Read score assets only after the predictions are fixed on disk.
    labels = {} if real else {r["id"]:r for r in read(root/"score"/f"labels-{receipt['scope']}.json")}
    path,cad,_ = old.table_inputs()
    betas = (-1.25,-1.05,-.35,*([0.]*7))
    body = old.ShapeBodyModel(path,betas)
    atlas = old.sample_atlas(body)
    verifier = old.StaticVerifier(body,**old.OPTIONS)
    whole = []
    for data in receipt["rows"]:
        row = data["row"]
        key = row["id"]
        cam = row["camera"]
        target_cam = row.get("cad_camera",cam)
        outcome = dict(id=key,source=row.get("source"),view=row.get("view"),slot=row.get("slot"),
                       family=row.get("family"),status=data["status"],arms={})
        whole.append(outcome)
        if data["status"]!="ok":
            continue
        q,t = old.initial(body,cam,data["hmr"])
        obs = data["detection"]
        modes = dict(raw=None)
        for name,record in data["modes"].items():
            modes[name] = {p:(s,np.asarray(x),w) for p,(s,x,w) in record["evidence"].items()}
        if real:
            contacts = [edge(atlas,p,"ground") for p in PARTS[2:4]]
            contacts += [edge(atlas,p,"table_top","support") for p in PARTS[:2]]
            ref = None
        else:
            label = labels[key]
            with np.load(root/"score"/f"{key}.npz",allow_pickle=False) as pose:
                ref = old.decode(body,pose["q"],pose["t"])[1]
            contacts = label["contacts"]
            modes["ideal"] = old.oracle(label)
        for name,evidence in modes.items():
            each = perf_counter()
            q_end,t_end,fitting = q,t,dict(status="raw")
            if evidence is not None:
                _,_,q_end,t_end,fitting = old.adapt(body,atlas,cad,cam,q,t,obs,evidence)
            j,m = old.physical(body,verifier,cad,atlas,q_end,t_end,contacts)
            v0,j0=old.decode(body,q,t)
            assessment = dict(strict=m["strict"],checks=m["full"]["checks"],
                              signed_ground_min_mm=m["signed_ground_min_mm"],parts=m["parts"],
                              contacts=m["full"]["contacts"],cad=m["full"]["cad"],
                              self_intersection=m["full"]["self_intersection"],
                              fit_status=fitting["status"],anchors=list(evidence or {}),
                              elapsed_s=perf_counter()-each,root_shift_mm=float(np.linalg.norm(j[0]-j0[0])*1000))
            outcome["arms"][name]=assessment
            if ref is not None:
                assessment.update(old.errors(j,ref,contacts))
                wrist = np.linalg.norm(j[20:22]-ref[20:22],axis=1)*1000
                assessment["per_wrist_mm"]=wrist.tolist()
                side = label["active_side"]
                assessment["action_side_wrist_mm"]=float(wrist[side]) if side is not None else None
                clear = [c["status"] for c in assessment["contacts"] if c["role"]=="clearance"]
                assessment["hover"]=all(c=="pass" for c in clear) if clear else None
                record=data["modes"].get(name,{})
                if "detail" in record:
                    _,_,_,active=old.choose_points(body,atlas,q,t,cam,evidence)
                    hit={part:point-[0,0,.003] for part,_,_,point,_ in active}
                    assessment["perception"] = [surface_metrics(p,d,hit.get(p["part"]),cad,target_cam)
                                                 for p,d in zip(label["parts"],record["detail"],strict=True)]
            path_pose=output.parent/"poses"
            path_pose.mkdir(exist_ok=True)
            np.savez_compressed(path_pose/f"{key}-{name}.npz",q=q_end,t=t_end)
        print(key,{k:r["strict"] for k,r in outcome["arms"].items()},flush=True)
    path_json=dict(scope=receipt["scope"],prediction_sha256=sha(frozen),wall_s=perf_counter()-start,
                   counts=dict(Counter(r["status"] for r in whole)),rows=whole)
    write(output,path_json)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("freeze","score"))
    p.add_argument("root",type=Path)
    p.add_argument("frozen",type=Path)
    p.add_argument("--split",choices=("train","validation","blind","development","real"),default="blind")
    p.add_argument("--weight",action="append",default=[])
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.step=="freeze":
        checkpoints=dict(x.split("=",1) for x in args.weight)
        freeze(args.root,args.frozen,args.split,{k:Path(v) for k,v in checkpoints.items()})
    else:
        score(args.root,args.frozen,args.output)
if __name__=="__main__":
    main()
