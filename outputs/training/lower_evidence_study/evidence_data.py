"""Load verified, registered image crops and their geometric reference points."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
HEIGHT = HERE.with_name("paired_height_study")
BENCH = HERE.with_name("bench_support_study")
sys.path.insert(0,str(HEIGHT))
from height_model import archive
from direct_model import BASE, digest, feet, project_joints, read, triangulate_joints
from direct_data import labels
from azimuth.collision import _body_regions
from azimuth.training.geometry_labels import _box_occlusion
from azimuth.training.upper_body_net import decode_pixels

LIFT = BASE.base.shared.lift
INITIAL = HERE.with_name("lower_body_material_contact_study")/"results/materials/weights.pt"
JOINTS = (4,5,7,8,10,11)
PIXELS = slice(2338,2358)
CONFIDENCE = slice(2358,2368)
CAMERAS = slice(2368,2384)
FEATURES = 2390


def crop_stack(body, root, split):
    manifest = root/"references"/f"{split}.json"
    rows = read(manifest)["examples"]
    capture = root/"captures"/f"{split}.json"
    hashes = read(capture)
    assert digest(manifest)==hashes["manifest"] and hashes["projection_max_px"]<.01
    assets = {key:feet.geometry(root/"furniture"/key) for key in sorted({r["furniture"] for r in rows})}
    images, cameras, coordinates, visible, framed, points, registration = [],[],[],[],[],[],[]
    regions = _body_regions(body.template)
    pads = [regions[side][name] for side in archive.SIDES for name in ("heel","forefoot")]
    receipt = {str(manifest):digest(manifest),str(capture):digest(capture)}
    for row in rows:
        _,_,joints,mesh = labels(root,row)
        ref = root/"references/cases"/row["id"]/"reference"
        receipt.update({str(ref/file):stamp for file,stamp in row["reference_sha256"].items()})
        stations = [mesh[ids][np.argsort(mesh[ids,2])[:6]].mean(0) for ids in pads]
        xyz = torch.tensor(np.vstack((joints[list(JOINTS)],stations)),dtype=torch.float32)
        asset = assets[row["furniture"]]
        boxes = [(box["min"],box["max"]) for box in asset["collision_boxes"]]
        for look in ("plain","varied"):
            folder = root/"captures"/look/"cases"/row["id"]/"views"
            calibration, alignment = (folder/file for file in ("cameras.json","registration.json"))
            registered = read(alignment)
            assert registered["furniture"]==asset["id"]
            raw = sorted(read(calibration),key=lambda camera:camera["id"])
            assert len(raw)==(6 if split=="train" else 3)
            records = feet.local_cameras(raw,registered["world_from_furniture"])
            receipt.update({str(calibration):digest(calibration),str(alignment):digest(alignment)})
            crops, cropped = [], []
            for camera in records:
                photo = folder/camera["image"]
                sha = digest(photo)
                assert sha==hashes["images"][photo.relative_to(root).as_posix()]
                receipt[str(photo)] = sha
                bounds=BASE.camera_crop(asset,camera)
                with Image.open(photo) as handle:
                    assert handle.size==(camera["width"],camera["height"])
                    crops.append(LIFT.image_tensor(handle.convert("RGB").crop(bounds)))
                cropped.append(LIFT.calibrated_crop(camera,bounds))
            rig = torch.stack(cropped)
            xy, depth = (x[0] for x in project_joints(xyz[None],rig[None]))
            frame = (depth>.05)&((xy>=0)&(xy<=1)).all(-1)
            centers = -(rig[:,:9].unflatten(-1,(3,3)).transpose(-2,-1) @ rig[:,9:12,None]).squeeze(-1)
            front = ~_box_occlusion(centers[:,None],xyz[None]-centers[:,None],boxes)
            images.append(torch.stack(crops))
            cameras.append(rig)
            coordinates.append(xy)
            framed.append(frame)
            visible.append(frame&front)
            points.append(xyz)
            registration.append((row["id"],look))
    for name,asset in assets.items():
        for file in ("furniture.json",asset["mesh"]):
            path = root/"furniture"/name/file
            receipt[str(path)] = digest(path)
    tensors = {key:torch.stack(values) for key,values in zip(
        ("images","cameras","xy","visible","framed","points"),(images,cameras,coordinates,visible,framed,points),strict=True)}
    return SimpleNamespace(**tensors,keys=registration,receipt=receipt)


@torch.no_grad()
def predictions(model, crops):
    pixels, confidence = [],[]
    for images in crops.images.flatten(0,1).split(32):
        logits, visibility = model(LIFT.normalize(images))
        pixels.append(decode_pixels(logits))
        confidence.append(visibility.sigmoid())
    shape = crops.images.shape[:2]
    return torch.cat(pixels).unflatten(0,shape),torch.cat(confidence).unflatten(0,shape)


def measurement(crops, observed):
    xy, confidence = observed
    xyz,valid = triangulate_joints(xy,crops.cameras,confidence.masked_fill(confidence<.20,0.))
    error = (xyz-crops.points)*1000.
    norm = error.norm(dim=-1)
    metric = {}
    for name,group in (("knee",slice(0,2)),("ankle",slice(2,4)),("foot",slice(4,6)),("sole",slice(6,10))):
        available = valid[:,group]
        sample = norm[:,group][available]
        vertical = error[:,group,2][available].abs()
        metric[name] = dict(n=int(available.sum()),total=available.numel(),
            median_mm=float(sample.median()) if len(sample) else None,
            mean_mm=float(sample.mean()) if len(sample) else None,
            vertical_mae_mm=float(vertical.mean()) if len(sample) else None)
    penalized = norm[:,0:6].masked_fill(~valid[:,0:6],250.)
    metric["ranking_mm"] = float(penalized.mean())
    metric["framed_rate"] = float(crops.framed.float().mean())
    metric["visible_rate"] = float(crops.visible.float().mean())
    return metric


def oracle(crops):
    return crops.xy,crops.visible.float()


def starting_locator():
    model = LIFT.lower_locator()
    model.load_state_dict(torch.load(INITIAL,weights_only=True,map_location="cpu")["lower"])
    return model
