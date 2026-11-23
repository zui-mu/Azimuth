"""Predict a direct, registered SMPL-X mesh from three calibrated RGB views."""
import argparse
from pathlib import Path

from PIL import Image
import torch

from local_data import HERE, engine, starts
from assess_local import load_checkpoint, stage_path
from contact_model import MODES, append_geometry
from direct_model import BASE, feet, read, write
from evidence_data import LIFT, predictions
from azimuth.training.pose_net import unpack_pose
from types import SimpleNamespace


def input_tokens(runtime, locator, asset, folder):
    records = sorted(read(folder/"cameras.json"), key=lambda row:row["id"])
    registration = read(folder/"registration.json")
    if registration["furniture"] != asset["id"] or len(records) != 3 or len({r["id"] for r in records}) != 3:
        raise ValueError("Expected three distinct cameras and matching registered furniture")
    cameras = feet.local_cameras(records, registration["world_from_furniture"])
    raw = runtime.tokens(folder, cameras, asset)[None]
    crops = []
    for camera in cameras:
        bounds = BASE.camera_crop(asset, camera)
        with Image.open(folder / camera["image"]) as image:
            if image.size != (camera["width"],camera["height"]):
                raise ValueError("Image size must match camera calibration")
            crops.append(LIFT.image_tensor(image.convert("RGB").crop(bounds)))
    xy, confidence = predictions(locator, SimpleNamespace(images=torch.stack(crops)[None]))
    image_and_landmarks = torch.cat((raw, xy.flatten(-2), confidence), dim=-1)
    return append_geometry(image_and_landmarks, asset)


@torch.no_grad()
def predict(stage, mode, case, asset_path, out, seed):
    root = stage_path(stage)
    experiment = read(root/"results/selection.json")
    group = experiment["modes"][mode]
    weight = group["representative"] if seed is None else next(r for r in group["trials"] if r["seed"] == seed)
    runtime, source, norm, locator = engine()
    model = load_checkpoint(source,runtime,norm,starts(),root,weight)
    asset = feet.geometry(asset_path)
    tokens = input_tokens(runtime,locator,asset,case)
    raw, logits, anchors = model.predict(tokens)
    q,t = unpack_pose(raw*norm["scale"]+norm["mean"],norm["fixed"])
    checks,joints = runtime.measurement(q[0],t[0],asset)
    BASE.base.shared.lift.export(out,runtime.body,q[0],t[0])
    gap = BASE.seat_gap(checks)
    write(out/"pose.json",dict(raw_69=raw[0].tolist(),pose=q[0].tolist(),translation=t[0].tolist(),
       contact_probability=logits[0].sigmoid().tolist() if mode in ("C","D") else None,
       contact_points_m=anchors[0].tolist() if mode in ("C","D") else None,
       joints_m=joints[:22].tolist(),seed=weight["seed"],mode=mode,weight_sha256=weight["sha256"]))
    write(out/"checks.json",dict(collision_free=BASE.clear(checks), seat_supported=gap is not None and -.1<=gap<=5.,
                                geometry=checks,seat_gap_mm=gap,feet_mm=BASE.foot_heights(checks).tolist()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("pilot","formal"),default="formal")
    parser.add_argument("--mode",choices=MODES,required=True)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--case",type=Path,required=True)
    parser.add_argument("--furniture",type=Path,required=True)
    parser.add_argument("--destination",type=Path,required=True)
    args=parser.parse_args()
    output=args.destination.resolve()
    if output.exists() or not output.is_relative_to(HERE):
        parser.error("Choose a new destination inside the local-contact experiment")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    predict(args.stage,args.mode,args.case.resolve(),args.furniture.resolve(),output,args.seed)
