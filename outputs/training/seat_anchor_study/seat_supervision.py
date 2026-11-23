"""Differentiable seat and pelvis checks for matched, one-pass pose training."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.with_name("paired_follow_study")
sys.path.insert(0,str(PARENT))
import follow_model as follow
from evidence_data import FEATURES
from direct_model import decode, digest, read
from azimuth.training.mesh_training import _BodySubset
from train_direct import fk

RESULTS = HERE/"results"
MODES = {"paired_control":(False,False),"real_seat":(True,False),"both_seats":(True,True)}


class SeatRegion:
    def __init__(self, body, mesh):
        self.ids = torch.cat((mesh.left_seat,mesh.right_seat)).unique()
        self.surface = _BodySubset(body,mesh.vertex_indices[self.ids])
        self.low,self.high,self.height = mesh.seat_low,mesh.seat_high,mesh.seat_z

    def distances(self, feet_and_hips, pelvis):
        xy = feet_and_hips[...,:2]
        miss = ((self.low-xy).relu()+(xy-self.high).relu()).sum(dim=-1)
        safe = miss==0.
        gap = feet_and_hips[...,2]-self.height
        inner = gap.masked_fill(~safe,torch.inf).amin(dim=-1)
        nearest = gap.gather(1,miss.argmin(dim=-1,keepdim=True)).squeeze(-1)
        bottom = torch.where(safe.any(dim=-1),inner,nearest)
        return torch.stack((bottom,pelvis-self.height,miss.amin(dim=-1)),dim=-1)

    def predict(self,q,t):
        vertices,joints = torch.vmap(self.surface)(q,t)
        return self.distances(vertices,joints[:,0,2])


def target_positions(runtime,data):
    trackers = [SeatRegion(runtime.body,g.base) for g in data.widgets]
    positions = data.surfaces.new_zeros((len(data.items),3))
    for n,region in enumerate(trackers):
        mask = data.groups==n
        positions[mask] = region.distances(data.surfaces[mask][:,region.ids],data.joints[mask,0,2])
    assert torch.isfinite(positions).all()
    assert positions[:,2].max() == 0.
    assert torch.all((-0.00011<=positions[:,0])&(positions[:,0]<=.00501))
    return trackers,positions


def estimate(geometry,data,q,t,indices):
    boxes = data.groups[indices]
    result = q.new_zeros((len(q),3))
    for n,tracker in enumerate(geometry):
        selected = (boxes==n).nonzero().flatten()
        if len(selected):
            result = result.index_copy(0,selected,tracker.predict(q[selected],t[selected]))
    return result


def anchor(predicted,target):
    gap = F.smooth_l1_loss(predicted[:,0]/.006,target[:,0]/.006,beta=.35)
    pelvis = F.smooth_l1_loss(predicted[:,1]/.015,target[:,1]/.015,beta=.35)
    outside = (predicted[:,2]/.01).mean()
    return .40*gap+.15*pelvis+.08*outside


def real_loss(model,norm,data,indices,views,geometry,targets):
    q,t,_ = decode(model,data.tokens[indices[:,None],views],norm)
    return anchor(estimate(geometry,data,q,t,indices),targets[indices])


def swap_loss(runtime,model,norm,data,pairs,views,geometry,targets,seat):
    a,b = pairs.unbind(dim=-1)
    raw = data.tokens[a[:,None],views]
    donor = data.tokens[b[:,None],views,FEATURES:]
    supplied = torch.cat((raw[...,:FEATURES],donor),dim=-1)
    q,t,_ = decode(model,torch.cat((raw,supplied)),norm)
    first,second = fk(runtime.body,q,t).chunk(2)
    changes = second-first
    truth = data.joints[b]-data.joints[a]
    joints = follow.FOOT_JOINTS
    legs = (changes[:,joints]-changes[:,0:1])/.04
    desired = (truth[:,joints]-truth[:,0:1])/.04
    loss = .85*F.smooth_l1_loss(legs,desired,beta=.3)
    if seat:
        actual = estimate(geometry,data,q,t,torch.cat((a,b)))
        expected = targets[torch.cat((a,b))]
        x,y = actual.chunk(2)
        expected_x,expected_y = expected.chunk(2)
        scales = actual.new_tensor((.006,.015))
        delta = (y-x)[:,:2]/scales
        desired_delta = (expected_y-expected_x)[:,:2]/scales
        loss = loss+.60*anchor(actual,expected)+.20*F.smooth_l1_loss(delta,desired_delta,beta=.35)
    return loss


def capture(runtime,locator,root,split):
    if root!=HERE:
        return follow.capture(runtime,locator,root,split)
    follow.evidence.SPLITS[root] = {"blind":(36,3)}
    try:
        return follow.evidence.dataset(runtime,locator,root,split)
    finally:
        del follow.evidence.SPLITS[root]


def source_states():
    prior = read(PARENT/"results/selection.json")["modes"]["paired"]
    heads, bases, _, baseline = follow.sources()
    return {row["seed"]:row for row in prior["trials"]},heads,bases,prior["representative"],baseline


def load_start(source,seed,source_records,heads,bases):
    return follow.checkpoint(source,source_records[seed],heads[seed],bases[seed],"paired")


def candidate(source,row,source_records,heads,bases):
    path = HERE/row["path"]
    start = source_records[row["seed"]]
    assert digest(path)==row["sha256"] and row["start_sha256"]==start["sha256"]
    model=load_start(source,row["seed"],source_records,heads,bases)
    model.lower.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model.eval()
