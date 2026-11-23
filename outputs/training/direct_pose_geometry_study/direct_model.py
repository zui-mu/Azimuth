"""A single SMPL-X prediction with optional calibrated upper-body evidence."""
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
SCENE = HERE.with_name('scene_robustness_study')
sys.path.insert(0,str(SCENE))
from assess_conditions import feet, digest, read, write, pose_measurement
from azimuth.training.geometry_pose_net import project_joints, triangulate_joints
from azimuth.training.pose_net import unpack_pose

BASE = feet.previous
RESULTS = HERE/'results'
UPPER = (16,17,18,19,20,21)
ACTIVE = (13,14,16,17,18,19,20,21)


def model_inputs():
    runtime = BASE.Runtime()
    current,normal = BASE.load_model('conditioned')
    path = SCENE/'wall_training/results/selection.json'
    chosen = read(path)['profiles']['mixed_wall']['picked']
    weight = SCENE/'wall_training'/chosen['path']
    assert digest(weight)==chosen['sha256']
    runtime.original.locator.location.load_state_dict(torch.load(weight,weights_only=True,map_location='cpu'))
    return runtime,current,normal


class DirectPose(nn.Module):
    def __init__(self, source, aligned):
        super().__init__()
        self.core = deepcopy(source)
        self.geometry = None
        self.register_buffer('upper_slots',torch.tensor([index*3+axis for index in ACTIVE for axis in range(3)]))
        if aligned:
            self.geometry = nn.Sequential(nn.Linear(99,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,len(ACTIVE)*3))
            nn.init.zeros_(self.geometry[-1].weight)
            nn.init.zeros_(self.geometry[-1].bias)

    def forward(self,tokens):
        raw, _ = self.core.predict(tokens)
        if self.geometry is None:
            return raw
        pixels = (tokens[...,1152:1164].unflatten(-1,(6,2))+1.)/2.
        confidences = tokens[...,1164:1170]
        cameras = tokens[...,1170:1186]
        confidence = torch.where(confidences>=.20,confidences,0.)
        points, valid = triangulate_joints(pixels,cameras,confidence)
        projected,_ = project_joints(points,cameras)
        errors = ((pixels-projected)*pixels.new_tensor([256.,192.])).norm(dim=-1)
        reprojection = (errors*confidence).sum(dim=1)/confidence.sum(dim=1).clamp_min(.01)
        arm_vectors = points[:,[2,3,4,5]] - points[:,[0,1,0,1]]
        arm_valid = valid[:,[2,3,4,5]] & valid[:,[0,1,0,1]]
        arm_vectors = torch.where(arm_valid[...,None],arm_vectors,0.)
        # Input contains 69 pose values and 30 triangulation/reliability features.
        # Relative limb geometry is combined with point validity via the absolute block.
        anchored = torch.cat((points[:,:2],arm_vectors),dim=1)
        reliable = (reprojection/25.).clamp(0.,4.)
        geometric = torch.cat((anchored.clamp(-1.5,1.5).flatten(1)*3.,valid.float(),reliable),dim=1)
        change = self.geometry(torch.cat((raw,geometric),dim=1))
        return raw.index_add(1,self.upper_slots,change)


def decode(model,tokens,normal):
    raw = model(tokens)
    q,t = unpack_pose(raw*normal['scale']+normal['mean'],normal['fixed'])
    return q,t,raw


def loaded(source, entry, group):
    path = HERE/entry['path']
    assert digest(path)==entry['sha256']
    model = DirectPose(source,group!='A')
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return model.eval()
