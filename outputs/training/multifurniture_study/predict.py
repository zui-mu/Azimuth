"""Reconstruct a three-view pose for a registered sitting furniture bundle."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from furniture import HERE, PROJECT, chair, features, geometry as load_geometry, local_cameras, read, write
from support_solver import fit_support

sys.path.insert(0,str(HERE.with_name('combined_motion_study')))
import run_study as preceding
from refine import Refiner, base, geometry, clear, foot_heights, image_evidence, image_scores, seat_gap
from azimuth.collision import assess_mesh

RESULTS = HERE/'results'
RGB_DIM = 2384


class PoseModel(nn.Module):
    def __init__(self, mode, pretrained):
        super().__init__()
        self.appearance = pretrained
        self.interaction = None
        if mode=='conditioned':
            self.interaction = nn.Sequential(nn.Linear(262,128),nn.SiLU(),nn.Linear(128,73))
            nn.init.zeros_(self.interaction[-1].weight)
            nn.init.zeros_(self.interaction[-1].bias)

    def predict(self,tokens):
        hidden = self.appearance.view(tokens[...,:RGB_DIM])
        pooled = torch.cat((hidden.mean(1),hidden.amax(1)),dim=1)
        pose = self.appearance.head(pooled)
        if self.interaction is None:
            return pose,None
        residual = self.interaction(torch.cat((pooled,tokens[:,0,RGB_DIM:]),dim=1))
        return pose+residual[:,:69],residual[:,69:]

    def forward(self,tokens):
        return self.predict(tokens)[0]


def camera_crop(asset,record):
    seat = asset['seat_contact']
    front = seat['y'][1]
    bounds = ((-.34,.34),(front-.30,front+.52),(asset['floor_z']-.04,seat['z']+.14))
    points = torch.tensor(list(product(*bounds)))[None]
    camera = base.shared.lift.camera_vector(record)[None,None]
    pixels,depth = base.shared.project_joints(points,camera)
    w,h = record['width'],record['height']
    if (depth<=.05).any():
        return (0,0,w,h)
    image = pixels[0,0]*torch.tensor([w,h])
    a = torch.floor(image.amin(0)-5).int().tolist()
    b = torch.ceil(image.amax(0)+5).int().tolist()
    box = (max(a[0],0),max(a[1],0),min(b[0],w),min(b[1],h))
    return box if box[2]-box[0]>=24 and box[3]-box[1]>=24 else (0,0,w,h)


class Runtime:
    def __init__(self):
        self.original = Refiner()
        self.body = self.original.body
        self._constraints = {}

    def constraints(self,asset):
        key = (asset['id'],tuple(features(asset)))
        if key not in self._constraints:
            self._constraints[key] = geometry.MeshTraining(self.body,asset)
        return self._constraints[key]

    @torch.no_grad()
    def tokens(self,folder,records,asset):
        if asset['kind']=='chair':
            evidence = self.original.tokens(folder,records)
        else:
            frames = base.shared.frames(folder,records)
            locator = self.original.locator
            spatial = []
            hook = locator.location.register_forward_pre_hook(lambda _,x:spatial.append(x[0][:,:24]))
            try:
                maps,visibility = locator(base.shared.lift.normalize(frames))
            finally:
                hook.remove()
            visual = F.adaptive_avg_pool2d(spatial.pop(),(6,8)).flatten(1)
            camera = torch.stack([base.shared.lift.camera_vector(record) for record in records])
            encoded = torch.cat((visual,base.shared.decode_pixels(maps).flatten(1)*2-1,visibility.sigmoid(),camera),1)
            crops,adjusted = [],[]
            for record in records:
                box = camera_crop(asset,record)
                with Image.open(folder/record['image']) as raw:
                    crops.append(base.shared.lift.image_tensor(raw.convert('RGB').crop(box)))
                adjusted.append(base.shared.lift.calibrated_crop(record,box))
            lower = base.encode_lower(torch.stack(crops),torch.stack(adjusted))
            evidence = torch.cat((encoded,lower),dim=1)
        features_tensor = torch.from_numpy(features(asset)).expand(len(evidence),-1)
        return torch.cat((evidence,features_tensor),dim=1)

    @torch.no_grad()
    def measurement(self,q,t,asset):
        vertices,joints = self.body(q,t)
        check = assess_mesh(vertices.numpy(),self.body.faces,asset,self.body.template)
        return check,joints

    def refine(self,q,t,tokens,asset,logits):
        if asset['kind']=='chair':
            return self.original.refine(q,t,tokens[:,:RGB_DIM])
        before,joints = self.measurement(q,t,asset)
        images = image_evidence(tokens[:,:RGB_DIM],joints)
        first_error = image_scores(images,joints)[1].item()
        heights = foot_heights(before)
        gaps = heights-heights.min()
        planted = gaps<8.
        support = ()
        if logits is not None:
            probabilities = logits.sigmoid()
            predicted = probabilities[2:]>=.65
            if predicted.any():
                planted = predicted
            if probabilities[:2].max().item()>=.68:
                support = (('left','right')[int(probabilities[:2].argmax())],)
        target = torch.where(planted,torch.full_like(gaps,.8),gaps.clamp(9.,65.))
        accepted = q,t,before,0.,first_error
        first_gap = seat_gap(before)
        need_fit = (not clear(before) or first_gap is None or first_gap>5.
                    or bool((heights[planted] > 5.).any()))
        method = 'unchanged' if not need_fit else 'unresolved'
        if need_fit:
            mesh = self.constraints(asset)
            after_pose,after_t = fit_support(mesh,q,t,(target/1000.).tolist(),seated_sides=support,
                                                image_loss=lambda j:image_scores(images,j)[0],max_updates=58)
            measured,new_joints = self.measurement(after_pose,after_t,asset)
            drift = (new_joints[:22]-joints[:22]).norm(dim=-1).mean().item()*1000.
            reprojection = image_scores(images,new_joints)[1].item()
            next_gap = seat_gap(measured)
            foot_error = (foot_heights(measured)-target).abs()
            preserve = ((next_gap is not None) and -0.1<=next_gap<=5. and float(foot_error.max())<=6.)
            if clear(measured) and preserve and drift<=35. and reprojection<=first_error+4.:
                accepted = after_pose,after_t,measured,drift,reprojection
                method = 'furniture_support_fit'
        pose,translation,after,drift,last_error = accepted
        gap = seat_gap(after)
        checks = dict(method=method,initial=before,final=after,collision_free=clear(after),
                      seat_supported=gap is not None and -.1<=gap<=5.,joint_drift_mm=drift,
                      image_error_px_before=first_error,image_error_px_after=last_error)
        return pose,translation,checks


def new_model(mode):
    source,normal = preceding.load_model('expanded')
    return PoseModel(mode,source),normal


def load_model(mode):
    model,normal = new_model(mode)
    if mode!='source':
        record = read(RESULTS/mode/'training.json')
        path = RESULTS/mode/record['weights']
        if preceding.digest(path)!=record['sha256']:
            raise ValueError('Furniture checkpoint checksum changed')
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['state'])
    return model.eval(),normal


def decode(model,tokens,normal):
    raw,logits = model.predict(tokens)
    q,t = base.unpack_pose(raw*normal['scale']+normal['mean'],normal['fixed'])
    return q,t,logits


def predict(folder,asset_folder,output,mode):
    target = output.resolve()
    if target.exists() or not target.is_relative_to(PROJECT):
        raise ValueError('Choose a new output directory inside Azimuth')
    asset = load_geometry(asset_folder)
    placement = read(folder/'registration.json')
    if placement['furniture']!=asset['id']:
        raise ValueError('Furniture bundle does not match the scene registration')
    records = sorted(read(folder/'cameras.json'),key=lambda row:row['id'])
    if len(records)!=3 or len({r['id'] for r in records})!=3:
        raise ValueError('Expected three different calibrated views')
    records = local_cameras(records,placement['world_from_furniture'])
    runtime = Runtime()
    model,normal = load_model(mode)
    with torch.no_grad():
        tokens = runtime.tokens(folder,records,asset)
        q,t,contact = decode(model,tokens[None],normal)
    q,t,checks = runtime.refine(q[0],t[0],tokens,asset,contact[0] if contact is not None else None)
    base.shared.lift.export(target,runtime.body,q,t)
    write(target/'checks.json',dict(**checks,furniture=asset['id'],mode=mode,mesh_frame='furniture_local'))
    write(target/'registration.json',placement)
    return checks


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--furniture',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--mode',choices=('source','mixed','conditioned'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    mode = args.mode or read(RESULTS/'decision.json')['recommended']
    result = predict(args.case,args.furniture,args.destination,mode)
    print({key:result[key] for key in ('collision_free','seat_supported','method')},flush=True)
    raise SystemExit(0 if result['collision_free'] else 2)
