"""C with calibrated lower-body evidence and optional seat surface supervision."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("bench_support_study")))
import bench_data as archive
from direct_model import decode, project_joints, triangulate_joints
from azimuth.training.mesh_training import CONTACT_SCALE_M, TRIANGLE_TOLERANCE_M, _BodySubset

LEG = (1,2,4,5,7,8,10,11)
ROOT_AND_LEG = (0,*LEG)
MODES = {"C_control":(False,False), "seat":(True,False), "lower":(False,True), "both":(True,True)}


class LowerPose(nn.Module):
    def __init__(self, baseline):
        super().__init__()
        self.baseline = baseline
        self.register_buffer("indices", torch.tensor([3*j+a for j in ROOT_AND_LEG for a in range(3)]+[66,67,68]))
        self.lower = nn.Sequential(nn.Linear(135,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,len(self.indices)))
        nn.init.zeros_(self.lower[-1].weight)
        nn.init.zeros_(self.lower[-1].bias)

    def forward(self,tokens):
        raw = self.baseline(tokens)
        pixels = (tokens[...,2338:2358].unflatten(-1,(10,2))+1.)/2.
        confidence = tokens[...,2358:2368]
        cameras = tokens[...,2368:2384]
        confidence = torch.where(confidence>=.20,confidence,0.)
        xyz, valid = triangulate_joints(pixels,cameras,confidence)
        projected,_ = project_joints(xyz,cameras)
        reprojection = (((pixels-projected).norm(dim=-1)*confidence).sum(dim=1)
                        / confidence.sum(dim=1).clamp_min(.01))
        furniture = tokens[:,0,2384:]
        height = .45+.10*furniture[:,:1]
        ground = ((xyz[...,2]+height)/.10).clamp(-6.,6.).masked_fill(~valid,0.)
        features = torch.cat((raw,xyz.clamp(-1.,1.).flatten(1)*3.,valid.float(),
                              (reprojection*6.).clamp(0.,4.),ground,furniture),dim=1)
        return raw.index_add(1,self.indices,self.lower(features))


class ContactLoss:
    """Keep each original term and optionally extend seat coverage and sole targets."""
    def __init__(self, base, body, asset, dense, relative):
        self.base = base
        self.relative = relative
        self.dense = dense
        if dense:
            faces = torch.as_tensor(body.faces,dtype=torch.long)
            weights = body.weights[:,[0,1,2,4,5]].sum(dim=-1)
            faces = faces[(weights[faces]>=.38).any(dim=-1)]
            ids = torch.cat((base.vertex_indices,faces.flatten())).unique(sorted=True)
            self.surface = _BodySubset(body,ids)
            self.original = torch.searchsorted(ids,base.vertex_indices)
            self.faces = torch.searchsorted(ids,faces)
            self.seat = next(i for i,box in enumerate(asset["collision_boxes"]) if box["name"]=="seat")
            self.barycentrics = body.template.new_tensor([
                [.5,.5,0.],[.5,0.,.5],[0.,.5,.5],[1/3,1/3,1/3],
                [2/3,1/3,0.],[2/3,0.,1/3],[1/3,2/3,0.],[0.,2/3,1/3],[1/3,0.,2/3],[0.,1/3,2/3]])

    def vertices(self,q,t):
        return torch.vmap(self.surface)(q,t)[0] if self.dense else self.base.vertices(q,t)

    def depth(self,points):
        lo,hi = self.base.chair_boxes[self.seat].unbind()
        return (torch.minimum(points-lo,hi-points).amin(dim=-1).amax(dim=1)-TRIANGLE_TOLERANCE_M).relu()

    def losses(self,predicted,reference):
        baseline = predicted[:,self.original] if self.dense else predicted
        terms = self.base.losses(baseline,reference)
        if self.dense:
            triangles = predicted[:,self.faces]
            samples = torch.einsum("si,bfij->bfsj",self.barycentrics,triangles).flatten(1,2)
            old_depth = self.depth(baseline)
            new_depth = torch.maximum(old_depth,self.depth(samples))
            # Replace only the seat's contribution inside the sum over furniture parts.
            terms["chair_penetration"] += ((new_depth.square()-old_depth.square())/CONTACT_SCALE_M**2).mean()
        if self.relative:
            for side in archive.SIDES:
                region = torch.cat((getattr(self.base,f"{side}_heel"),getattr(self.base,f"{side}_forefoot")))
                gap_pred = (baseline[:,region,2].amin(dim=1)-self.base.floor_z)/CONTACT_SCALE_M
                gap_ref = (reference[:,region,2].amin(dim=1)-self.base.floor_z)/CONTACT_SCALE_M
                terms["sole_contact"] += 1.8*F.smooth_l1_loss(gap_pred,gap_ref,beta=.5)
        return terms
