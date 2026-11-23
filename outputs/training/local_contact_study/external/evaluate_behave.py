"""Evaluate calibrated real RGB triplets with the frozen Azimuth prior or A through D."""

import argparse
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch

from prepare_behave import ROOT, blur_face, projected_mask, iou, read_json, undistort, undistort_grid, write_json

sys.path.insert(0,str(ROOT.parent))
from local_data import engine, starts, starting_model
from contact_model import INPUT_WIDTH
from assess_local import load_checkpoint, stage_path
from predict_local import input_tokens
from direct_model import BASE, decode, feet
from azimuth.training.pose_net import unpack_pose


@torch.no_grad()
def evaluate(name, stage, seed):
    folder = ROOT/"behave_cases"/name
    asset = feet.geometry(folder/"furniture")
    runtime, source, norm, locator = engine()
    starting = starts()
    prior = starting_model(source,seed,starting)
    case = folder/"case"
    tokens = input_tokens(runtime,locator,asset,case)
    q,t,raw = decode(prior,tokens[...,:INPUT_WIDTH],norm)
    outputs = {"prior":(q,t,raw,None)}
    lock_path = stage_path(stage)/"results/selection.json" if stage else None
    if lock_path:
        lock = read_json(lock_path)
        for mode, group in lock["modes"].items():
            selected = next(r for r in group["trials"] if r["seed"]==seed)
            model = load_checkpoint(source,runtime,norm,starting,lock_path.parent.parent,selected)
            raw, logits, _ = model.predict(tokens)
            q,t = unpack_pose(raw*norm["scale"]+norm["mean"],norm["fixed"])
            outputs[mode] = q,t,raw,logits if mode in ("C","D") else None
    alignment = read_json(folder/"alignment.json")
    cameras = read_json(case/"cameras.json")
    source_rgb = ROOT/alignment["source"]
    mask_data = []
    for record in cameras:
        camera = int(record["id"].removeprefix("k"))
        _,grid,original_size = undistort_grid(camera,(record["width"],record["height"]))
        mask_data.append(undistort(source_rgb/f"k{camera}.person_mask.jpg",grid,original_size).convert("L").point(lambda v:v>127,mode="1"))
    results, outlines = {}, {}
    for mode, (q,t,raw,logits) in outputs.items():
        body_vertices, joints = runtime.body(q[0],t[0])
        measured, _ = runtime.measurement(q[0],t[0],asset)
        r = dict(raw_69=raw[0].tolist(), pose=q[0].tolist(), translation=t[0].tolist(),
                predicted_contact_probability=None if logits is None else logits[0].sigmoid().tolist(),
                whole_body_floor_depth_mm=measured["ground_penetration_mm"],
                proxy_penetration_depth_mm=measured["maximum_sampled_penetration_mm"],
                proxy_intersecting_triangles=measured["intersecting_triangles_by_component"],
                floor_sole_gaps_mm=BASE.foot_heights(measured).tolist(), seat_gap_mm=BASE.seat_gap(measured),
                collision_free_on_proxy=BASE.clear(measured), projected_person_mask_iou=[])
        outlines[mode] = []
        for record, observed in zip(cameras,mask_data,strict=True):
            pred = projected_mask(body_vertices.numpy(),runtime.body.faces,record)
            r["projected_person_mask_iou"].append(iou(pred,observed))
            outlines[mode].append(pred.convert("L").filter(ImageFilter.FIND_EDGES))
        if raw.shape != (1,69):
            raise ValueError("Expected exactly 69 output parameters")
        np.savez_compressed(folder/f"mesh_{mode}_{seed}_{stage or 'frozen'}.npz", vertices=body_vertices.numpy(),
                            faces=runtime.body.faces,joints_m=joints.numpy())
        results[mode] = r
        print(mode,{k:v for k,v in r.items() if k not in {"raw_69","pose","translation"}},flush=True)
    write_json(folder/f"evaluation_{seed}_{stage or 'frozen'}.json",dict(
        sample=name,selected_by="fixed timestamps in sequences from official BEHAVE test list", seed=seed, stage=stage or "frozen",
        interpretation="Real RGB coverage and alignment probe. Contacts measured against registered approximate boxes and estimated floor."
                       " No strict contact accuracy against SMPL-H pseudo-ground truth is asserted.", results=results))
    photos = []
    for record, observed in zip(cameras,mask_data,strict=True):
        with Image.open(case/record["image"]) as image:
            photos.append(blur_face(image.convert("RGB"),observed))
    width,height = photos[0].size
    compare = Image.new("RGB",(width*len(photos),(height+24)*len(results)),"#1a2027")
    draw = ImageDraw.Draw(compare)
    for idx,(mode,group) in enumerate(outlines.items()):
        for col,(photo,label,outline,score) in enumerate(zip(photos,mask_data,group,results[mode]["projected_person_mask_iou"],strict=True)):
            y = (height+24)*idx
            image = photo.copy()
            image.paste("orange",(0,0,width,height),label.convert("L").filter(ImageFilter.FIND_EDGES))
            image.paste("cyan",(0,0,width,height),outline)
            draw.text((width*col+8,y+6),f"{mode} / camera {col} / IoU {score:.3f}",fill="white")
            compare.paste(image,(width*col,y+24))
    compare.save(folder/f"evaluation_{seed}_{stage or 'frozen'}_local.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--stage", choices=("pilot","formal"))
    parser.add_argument("--seed", type=int, default=343702)
    args = parser.parse_args()
    if not args.case.startswith("behave_Date03_") or not (ROOT/"behave_cases"/args.case).resolve().is_relative_to(ROOT):
        parser.error("Expected a prepared local Date03 case id")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    evaluate(args.case,args.stage,args.seed)
