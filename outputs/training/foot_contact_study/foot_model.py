"""Calibrated foot-crop evidence for per-foot height and three contact states."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name('multifurniture_study')
PROJECT = HERE.parents[2]
sys.path.insert(0,str(PRIOR))
import predict as previous
from furniture import features, geometry, local_cameras, read, write
from support_solver import floor_heights

RESULTS = HERE/'results'
base = previous.base
BODY_JOINTS = ((7,10),(8,11))
PATCH = 64
SEED = 26112031


class FootNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,28,3,2,1),nn.GroupNorm(4,28),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten())
        self.view = nn.Sequential(nn.Linear(252+20,72),nn.LayerNorm(72),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(288+8,112),nn.SiLU(),nn.Dropout(.08),nn.Linear(112,5))

    def forward(self,patches,camera,prior):
        batch,views,sides = patches.shape[:3]
        visual = self.image(patches.float().flatten(0,2)/127.5-1.).reshape(batch,views,sides,252)
        hidden = self.view(torch.cat((visual,camera),dim=-1))
        pooled = torch.cat((hidden.mean(1),hidden.amax(1)),dim=-1).flatten(1)
        result = self.head(torch.cat((pooled,prior),dim=1))
        return result[:,:3],result[:,3:].sigmoid()*65.


def bounds(center, record, floor):
    points = np.asarray([[center[0]+x,center[1]+y,floor+z] for x,y,z in
                         product((-.125,.125),(-.185,.185),(-.045,.19))])
    position = points @ np.asarray(record['R']).T + np.asarray(record['t'])
    w,h = record['width'],record['height']
    if (position[:,2]<=.05).any():
        return (0,0,w,h)
    uvw = position @ np.asarray(record['K']).T
    uv = uvw[:,:2]/uvw[:,2:]
    low = uv.min(0)
    high = uv.max(0)
    # Use a square in the source pixel coordinates, leaving first-order scale cues intact.
    mid = (low+high)/2
    radius = max((high-low).max()*.58,9.)
    a = np.floor(mid-radius).astype(int)
    b = np.ceil(mid+radius).astype(int)
    return (max(a[0],0),max(a[1],0),min(b[0],w),min(b[1],h))


def point_uv(point,record,box):
    p = np.asarray(record['R']) @ point + np.asarray(record['t'])
    if p[2]<.02:
        return [.5,.5]
    image = np.asarray(record['K']) @ p
    local = (image[:2]/image[2]-np.asarray(box[:2])) / (np.asarray(box[2:])-np.asarray(box[:2]))
    return np.clip(local,-1.,2.).tolist()


def local_images(folder, records, joints, floor):
    points = np.asarray(joints)
    centers = [points[list(ids)].mean(0) for ids in BODY_JOINTS]
    native,down,cameras = [],[],[]
    for record in records:
        with Image.open(folder/record['image']) as opened:
            full = opened.convert('RGB')
        if full.size!=(record['width'],record['height']):
            raise ValueError('Raster does not match the supplied calibration')
        small = full.resize((max(1,full.width//2),max(1,full.height//2)),Image.Resampling.LANCZOS)
        hi_view,lo_view,co_view = [],[],[]
        for center in centers:
            box = bounds(center,record,floor)
            if box[2]-box[0]<4 or box[3]-box[1]<4:
                box = (0,0,full.width,full.height)
            scale = np.asarray([small.width/full.width,small.height/full.height]*2)
            small_box = tuple(np.rint(np.asarray(box)*scale).astype(int))
            floor_point = center.copy()
            floor_point[2] = floor
            camera = base.shared.lift.calibrated_crop(record,box)
            aux = point_uv(center,record,box)+point_uv(floor_point,record,box)
            co_view.append(torch.cat((camera,torch.tensor(aux,dtype=torch.float32))))
            for frame, crop, results in ((full,box,hi_view),(small,small_box,lo_view)):
                patch = frame.crop(crop).resize((PATCH,PATCH),Image.Resampling.BILINEAR)
                results.append(torch.from_numpy(np.asarray(patch).transpose(2,0,1).copy()))
        native.append(torch.stack(hi_view))
        down.append(torch.stack(lo_view))
        cameras.append(torch.stack(co_view))
    return torch.stack(native),torch.stack(down),torch.stack(cameras)


def context(asset,heights):
    return torch.cat((torch.from_numpy(features(asset)),heights.clamp(-40.,90.)/45.))


def state_for_heights(heights):
    return torch.where(heights.amax(-1)>8.,heights.argmax(-1)+1,
                       torch.zeros_like(heights.argmax(-1)))


def planted_heights(logits,height):
    chosen = logits.argmax(-1)
    lifted = chosen[:,None] == torch.tensor([1,2],device=height.device)
    return torch.where(lifted,height.clamp(9.,65.),height.clamp(.3,4.5))


@torch.no_grad()
def inputs(runtime,model,normal,folder,records,asset,tokens=None):
    if tokens is None:
        tokens = runtime.tokens(folder,records,asset)
    q,t,contacts = previous.decode(model,tokens[None],normal)
    p,t = q[0],t[0]
    mesh = runtime.constraints(asset)
    surface,joints = mesh.surface(p,t)
    original = floor_heights(mesh,surface)*1000.
    high,low,camera = local_images(folder,records,joints,asset['floor_z'])
    return dict(q=p,t=t,contact=None if contacts is None else contacts[0],high=high,low=low,camera=camera,
                original=original,prior=context(asset,original),tokens=tokens)


def load_head(mode):
    path = RESULTS/mode/'weights.pt'
    info = read(RESULTS/mode/'training.json')
    if previous.preceding.digest(path)!=info['sha256']:
        raise ValueError('Foot model weights changed since validation')
    model = FootNet()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])
    return model.eval()
