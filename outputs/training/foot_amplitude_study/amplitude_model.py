"""Separate ground support from the measured height of the raised foot."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
MIX = HERE.with_name("mixed_support_study")
sys.path.insert(0,str(MIX))
import mix_model as mix
from evidence_data import FEATURES
from direct_model import decode,digest,read
from train_direct import fk

RESULTS = HERE/"results"
MODES = {"old_floor":(False,False),"split_height":(True,False),"split_pair":(True,True)}


def predicted_gaps(data,q,t,ix,regions):
    posed = q.new_zeros((len(q),2))
    groups = data.groups[ix]
    for i,part in enumerate(regions):
        found = (groups==i).nonzero().flatten()
        if len(found):
            posed=posed.index_copy(0,found,part.predict(q[found],t[found]))
    return posed


def foot_loss(data,q,t,ix,regions,values,sides,split):
    predicted=predicted_gaps(data,q,t,ix,regions)
    true=values[ix]
    direction=sides[ix]
    planted=torch.stack((direction!=1,direction!=-1),dim=-1)
    error=F.smooth_l1_loss(predicted/.008,true/.008,beta=.30,reduction="none")
    contact=(error*planted).sum()/planted.sum().clamp_min(1)
    below=((.0003-predicted).relu()/.008).square().mean()
    raised=direction!=0
    desired=(.60*direction*(true[:,0]-true[:,1])).clamp(0.,.012)
    ordering=((desired-direction*(predicted[:,0]-predicted[:,1])).relu()/.012).square()
    rank=(ordering*raised).sum()/raised.sum().clamp_min(1)
    result=.38*contact+.42*below+.18*rank
    if split:
        lifted=~planted
        height=F.smooth_l1_loss(predicted/.012,true/.012,beta=.32,reduction="none")
        result=result+.34*(height*lifted).sum()/lifted.sum().clamp_min(1)
    return result


def pair_loss(runtime,model,norm,data,pairs,views,regions,values,additional):
    source,donor=pairs.unbind(dim=-1)
    original=data.tokens[source[:,None],views]
    switch=torch.cat((original[...,:FEATURES],data.tokens[donor[:,None],views,FEATURES:]),dim=-1)
    q,t,_=decode(model,torch.cat((original,switch)),norm)
    left,right=fk(runtime.body,q,t).chunk(2)
    difference=right-left
    truth=data.joints[donor]-data.joints[source]
    feet=mix.seat.follow.FOOT_JOINTS
    predicted=(difference[:,feet]-difference[:,0:1])/.04
    expected=(truth[:,feet]-truth[:,0:1])/.04
    result=.85*F.smooth_l1_loss(predicted,expected,beta=.3)
    if additional:
        first,second=predicted_gaps(data,q,t,torch.cat((source,donor)),regions).chunk(2)
        span=second-first
        target=values[donor]-values[source]
        result=result+.25*F.smooth_l1_loss(span/.016,target/.016,beta=.32)
    return result


def capture(runtime,locator,root,split):
    if root!=HERE:
        return mix.capture(runtime,locator,root,split)
    mix.seat.follow.evidence.SPLITS[HERE]={"blind":(32,3)}
    try:
        return mix.seat.follow.evidence.dataset(runtime,locator,root,split)
    finally:
        del mix.seat.follow.evidence.SPLITS[HERE]


def beginnings():
    record=read(MIX/"results/selection.json")["modes"]
    return {x["seed"]:x for x in record["mixed"]["trials"]},mix.starts(),record


def start(source,seed,begin):
    return mix.checkpoint(source,begin[0][seed],begin[1])


def checkpoint(source,entry,begin):
    file=HERE/entry["path"]
    seed=entry["seed"]
    assert digest(file)==entry["sha256"] and entry["initial_sha256"]==begin[0][seed]["sha256"]
    model=start(source,seed,begin)
    model.lower.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
    return model.eval()
