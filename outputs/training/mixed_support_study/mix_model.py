"""Support measurements and locked pose heads for the mixed-furniture comparison."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SEAT = HERE.with_name("seat_anchor_study")
sys.path.insert(0,str(SEAT))
import seat_supervision as seat
from direct_model import digest, read
from azimuth.training.mesh_training import _BodySubset

RESULTS = HERE/"results"
MODES = ("old_data","mixed","mixed_floor")
SIZES = {"train":(48,6),"val":(16,3),"blind":(32,3)}


class SoleRegion:
    def __init__(self,body,mesh):
        self.ids = torch.cat(tuple(getattr(mesh,f"{side}_{part}")
            for side in ("left","right") for part in ("heel","forefoot"))).unique()
        self.surface = _BodySubset(body,mesh.vertex_indices[self.ids])
        self.indices = [torch.searchsorted(self.ids,torch.cat((getattr(mesh,f"{s}_heel"),
                                                               getattr(mesh,f"{s}_forefoot"))))
                        for s in ("left","right")]
        self.floor = mesh.floor_z

    def distances(self,vertices):
        return torch.stack([vertices[:,ids,2].amin(dim=-1)-self.floor for ids in self.indices],dim=-1)

    def predict(self,q,t):
        vertices,_ = torch.vmap(self.surface)(q,t)
        return self.distances(vertices)


def floor_targets(runtime,data):
    regions = [SoleRegion(runtime.body,g.base) for g in data.widgets]
    target = data.surfaces.new_zeros((len(data.items),2))
    for i,region in enumerate(regions):
        mask=data.groups==i
        target[mask] = region.distances(data.surfaces[mask][:,region.ids])
    side = torch.tensor([(1 if item["row"].get("lifted_side")=="left" else
                          -1 if item["row"].get("lifted_side")=="right" else 0) for item in data.items])
    assert torch.isfinite(target).all() and target.min()>=-.00011
    return regions,target,side


def floors(data,q,t,ix,regions,values,sides):
    identifiers = data.groups[ix]
    predicted = q.new_zeros((len(q),2))
    for i,region in enumerate(regions):
        group = (identifiers==i).nonzero().flatten()
        if len(group):
            predicted = predicted.index_copy(0,group,region.predict(q[group],t[group]))
    true = values[ix]
    signed = sides[ix]
    planted = torch.stack((signed!=1,signed!=-1),dim=-1)
    support = F.smooth_l1_loss(predicted/.008,true/.008,beta=.30,reduction="none")
    contact = (support*planted).sum()/planted.sum().clamp_min(1)
    below = ((.0003-predicted).relu()/.008).square().mean()
    is_raised = signed!=0
    desired = (.60*signed*(true[:,0]-true[:,1])).clamp(0.,.012)
    ordering = ((desired-signed*(predicted[:,0]-predicted[:,1])).relu()/.012).square()
    rank_error = (ordering*is_raised).sum()/is_raised.sum().clamp_min(1)
    return .38*contact+.42*below+.18*rank_error


def capture(runtime,locator,root,split):
    if root!=HERE:
        return seat.capture(runtime,locator,root,split)
    seat.follow.evidence.SPLITS[HERE] = SIZES
    try:
        return seat.follow.evidence.dataset(runtime,locator,root,split)
    finally:
        del seat.follow.evidence.SPLITS[HERE]


def starts():
    saved = read(SEAT/"results/selection.json")["modes"]["real_seat"]
    upstream,heads,bases,_,baseline = seat.source_states()
    return {x["seed"]:x for x in saved["trials"]},upstream,heads,bases,saved["representative"],baseline


def initial(source,seed,files):
    catalog,upstream,heads,bases,_,_ = files
    return seat.candidate(source,catalog[seed],upstream,heads,bases)


def checkpoint(source,record,initial_files):
    path=HERE/record["path"]
    seed=record["seed"]
    assert digest(path)==record["sha256"] and record["initial_sha256"]==initial_files[0][seed]["sha256"]
    model=initial(source,seed,initial_files)
    model.lower.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model.eval()
