"""Derive matched counterfactual inputs while keeping the original C tokens fixed."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.with_name("lower_evidence_study")
sys.path.insert(0,str(EVIDENCE))
import pose_evidence as evidence
from evidence_data import FEATURES
from direct_model import decode, digest, read
from train_direct import fk

RESULTS = HERE/"results"
MODES = {"ordinary":(False,False),"paired":(True,False),"paired_masked":(True,True)}
FOOT_JOINTS = (7,8,10,11)

_spec = spec_from_file_location("lower_evidence_metrics",EVIDENCE/"evaluate.py")
metrics = module_from_spec(_spec)
_spec.loader.exec_module(metrics)


class LowerInput(nn.Module):
    def __init__(self, head, slots, mask):
        super().__init__()
        self.head = head
        hidden = torch.zeros(135,dtype=torch.bool)
        if mask:
            hidden[slots] = True
        self.register_buffer("hidden",hidden,persistent=False)

    def forward(self, features):
        return self.head(features.masked_fill(self.hidden,0.))


def prior_model(source,entry,base,masked):
    model = evidence.final_model(source,entry,base)
    model.lower = LowerInput(model.lower,model.indices,masked)
    return model


def checkpoint(source,record,entry,base,mode):
    path = HERE/record["path"]
    assert digest(path)==record["sha256"] and record["source_sha256"]==entry["sha256"]
    model = prior_model(source,entry,base,MODES[mode][1])
    model.lower.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model.eval()


def sources():
    previous = read(EVIDENCE/"results/pose_selection.json")["modes"]["trained_locator"]
    height = read(evidence.HEIGHT/"results/selection.json")["modes"]["C_control"]
    return ({row["seed"]:row for row in previous["trials"]},{row["seed"]:row for row in height["trials"]},
            previous["representative"],height["representative"])


def capture(runtime, locator, root, split):
    if root!=HERE:
        return evidence.dataset(runtime,locator,root,split)
    evidence.SPLITS[root] = {"blind":(24,3)}
    try:
        return evidence.dataset(runtime,locator,root,split)
    finally:
        del evidence.SPLITS[root]


def directed_pairs(data):
    cases = {(t["row"]["id"], t["look"]):i for i,t in enumerate(data.items)}
    pairs = []
    for (name,look),i in cases.items():
        row = data.items[i]["row"]
        side = row["action"]
        if side not in ("left","right"):
            continue
        other = "right" if side=="left" else "left"
        relative = name.rsplit("_",1)[0]
        j = cases[relative+"_"+other,look]
        first,second = data.items[i],data.items[j]
        assert first["row"]["family"]==second["row"]["family"]
        assert first["row"]["furniture"]==second["row"]["furniture"]
        assert first["records"]==second["records"]
        pairs.append((i,j))
    return torch.tensor(pairs,dtype=torch.long)


def pair_moves(body,model,norm,data,pairs,views):
    left,right = pairs.unbind(dim=-1)
    original = data.tokens[left[:,None],views]
    donor = data.tokens[right[:,None],views,FEATURES:]
    swapped = torch.cat((original[...,:FEATURES],donor),dim=-1)
    q,t,_ = decode(model,torch.cat((original,swapped)),norm)
    first,second = fk(body,q,t).chunk(2)
    delta = second[:,FOOT_JOINTS]-first[:,FOOT_JOINTS]
    pelvis = second[:,0:1]-first[:,0:1]
    truth = data.joints[right]-data.joints[left]
    relative = truth[:,FOOT_JOINTS]-truth[:,0:1]
    return delta,pelvis,relative,truth[:,FOOT_JOINTS]


def pair_loss(body,model,norm,data,pairs,views):
    movement,pelvis,truth,_ = pair_moves(body,model,norm,data,pairs,views)
    return F.smooth_l1_loss((movement-pelvis)/.04,truth/.04,beta=.3)


@torch.no_grad()
def sensitivity(body,model,norm,data,pairs):
    views = torch.arange(data.tokens.shape[1]).expand(len(pairs),-1)
    movement,pelvis,truth,world_truth = pair_moves(body,model,norm,data,pairs,views)
    relative = movement-pelvis
    projection = (relative*truth).sum(dim=-1)/truth.norm(dim=-1).clamp_min(.0001)
    active = truth.norm(dim=-1)>.010
    return dict(triplets=len(pairs),world_motion_mm=float(movement.norm(dim=-1).mean()*1000),
        world_reference_mm=float(world_truth.norm(dim=-1).mean()*1000),
        relative_motion_mm=float(relative.norm(dim=-1).mean()*1000),
        relative_reference_mm=float(truth.norm(dim=-1).mean()*1000),
        relative_error_mm=float((relative-truth).norm(dim=-1).mean()*1000),
        toward_reference_mm=float(projection[active].mean()*1000),
        aligned=int((projection[active]>=.5*truth.norm(dim=-1)[active]).sum()),active_joints=int(active.sum()))
