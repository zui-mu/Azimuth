"""Render calibrated development evidence and reopen eligible Blender exports."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from ..asset_contract import sha256
from ..assets.posed import export_bound_pose
from ..assets.roundtrip import read_json, write_json
from ..camera.media import render_worker
from ..dataset.l5 import copy_binding, resolve
from ..dataset.l5_contract import surface_regions
from ..geometry.wholebody import roster


def board(case,source,asset,shared,folder,metrics):
    dest=folder/"review"
    dest.mkdir(exist_ok=True)
    lock=read_json(source/"camera_lock.json")
    cameras=[lock["cameras"][0],lock["cameras"][4]]
    v,f,_=surface_regions(asset["cad"],asset["surfaces"])
    mesh=dest/"cad.npz"
    np.savez_compressed(mesh,vertices=v,faces=f)
    items=[(source/"rgb","原始 RGB")]
    rendered={}
    for arm in ("A","B"):
        for phase in ("first","final"):
            root=folder/arm/phase
            data=metrics[arm,phase]
            digest=sha256(root/"pose.npz")
            if digest not in rendered:
                path=dest/f"{arm}-{phase}"
                path.mkdir(exist_ok=True)
                if not all((path/f"{c['id']}.png").exists() for c in cameras):
                    render_worker(shared["blender"],"render_pose",
                         dict(cad_mesh=str(mesh),body_mesh=str(root/"geometry.npz"),frames=cameras),path)
                rendered[digest]=path
            label=f"{arm}  {'首摆' if phase=='first' else 'P5D 后'}  ·  "
            label+=f"{data.get('mpjpe55_mm',float('nan')):.1f} mm  ·  冻结 {data['status']}"
            items.append((rendered[digest],label))
    w,h,header=470,288,39
    page=Image.new("RGB",(2*w,len(items)*h+header),"#172536")
    pen=ImageDraw.Draw(page)
    title=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",20)
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",16)
    pen.text((9,6),case["pose_id"]+"   拟合 / 留出",font=title,fill="#fff")
    for i,(path,label) in enumerate(items):
        for j,camera in enumerate(cameras):
            with Image.open(path/f"{camera['id']}.png") as image:
                tile=image.convert("RGB")
                tile.thumbnail((w-12,h-29),Image.Resampling.LANCZOS)
                page.paste(tile,(j*w+(w-tile.width)//2,i*h+header))
            pen.text((j*w+6,i*h+header+h-24),label,font=font,fill="#fff")
    path=dest/"same-camera.png"
    page.save(path)
    return dict(path=str(path),sha256=sha256(path),frames=[c["id"] for c in cameras])


def delivery(case,arm,data,folder,asset,shared):
    dest=folder/("qualified-"+arm if data["status"]=="pass" else "diagnostic-"+arm)
    binding=copy_binding(shared["binding"],asset["cad"],dest/"binding")
    geom=folder/arm/"final"
    info=dict(case=case["pose_id"],arm=arm,qualified=data["status"]=="pass")
    manifest,reload,deviation=export_bound_pose(binding,asset["cad"],shared["template"],shared["blender"],
            geom/"pose.npz",geom/"geometry.npz",dest,identity="three_view_wholebody",comparison=info)
    path=dest/"posed_body.blend"
    return dict(**info,blend=str(path),blend_sha256=sha256(path),manifest=str(manifest),
                reopen=reload,export_vs_prediction=deviation)


def main(dataset,run):
    assessments=read_json(run/"evaluation"/"results.json")
    cases,assets,shared=roster(dataset)
    validation={c["pose_id"]:c for c in cases if c["split"]=="validation"}
    idx={(r["case"],r["arm"],r["phase"]):r for r in assessments["rows"]}
    exports=[]
    has_pass=any(r["status"]=="pass" and r["phase"]=="final" for r in assessments["rows"])
    diagnostic=min(validation,key=lambda c:idx[c,"B","first"].get("mpjpe55_mm",float("inf")))
    for ident,case in validation.items():
        asset=assets[case["furniture_id"]]
        folder=run/"evaluation"/ident
        for arm in ("A","B"):
            entry=idx[ident,arm,"final"]
            if entry["status"]=="pass" or (not has_pass and ident==diagnostic and arm=="B"):
                exports.append(delivery(case,arm,entry,folder,asset,shared))
    write_json(run/"delivery.json",dict(exports=exports))
    boards={}
    for ident,case in validation.items():
        asset=assets[case["furniture_id"]]
        folder=run/"evaluation"/ident
        boards[ident]=board(case,resolve(dataset,case["case_dir"]),asset,shared,folder,
                            {(a,p):idx[ident,a,p] for a in ("A","B") for p in ("first","final")})
        write_json(run/"boards.json",boards)
        print("rendered",ident,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset",type=Path)
    ap.add_argument("run",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1)
    main(args.dataset,args.run)

