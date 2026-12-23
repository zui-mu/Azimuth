"""Loss attribution without optimizer steps. Diagnostic perturbations never persist."""
from random import Random
from statistics import median
import torch

from training.decoder_finetune import batch_sampler
from training.losses.target_decoder_loss import LOSS, GRADIENT_TERMS, training_loss

SLICES = {"xy":slice(2),"z":slice(2,3),"position":slice(3),"rotation":slice(3,6),"swivel":slice(6,7)}
OFFSETS = ((0,0,0,0,0,0),(.02,-.02,-.025,.04,0,0),(.12,-.18,-.12,.21,0,0),
           (-.16,.17,-.18,-.28,.12,-.16),(.18,.06,-.25,.25,-.08,.17),(0,-.2,-.1,0,.35,0))


def norms(weight, bias):
    return {k:float((weight[s].square().sum()+bias[s].square().sum()).sqrt()) for k,s in SLICES.items()}


def short_probe(res, training, seed, cuts):
    model = res.decoder.eval()
    layer = model.mapping[-1]
    saved = layer.bias.detach().clone()
    batches = batch_sampler(training,Random(seed))
    best = {k:{} for k in GRADIENT_TERMS}
    ratios = []
    try:
        for mode,offset in enumerate(OFFSETS):
            with torch.no_grad():
                layer.bias.copy_(saved)
                layer.bias[:6] += layer.bias.new_tensor(offset)
            for n in range(6):
                entries = next(batches)
                _,terms = training_loss(model,res,entries)
                current = {}
                for k in GRADIENT_TERMS:
                    if not terms[k].isfinite():
                        raise ValueError(k)
                    if float(terms[k].detach()) <= 1e-12:
                        continue
                    g = torch.autograd.grad(terms[k],(layer.weight,layer.bias),retain_graph=True)
                    if not all(t.isfinite().all() for t in g):
                        raise ValueError(k)
                    current[k] = norms(*g)
                    for axis in ("xy","z","position","rotation"):
                        if current[k][axis]>1e-8:
                            best[k].setdefault(axis,dict(mode=mode,batch=n,norm=current[k][axis]))
                if {"palm_contact","sdf_inside","combined_valve","avoidance"} <= current.keys():
                    branches = {}
                    for axis in ("xy","z","position","rotation"):
                        a,b = (current[k][axis] for k in ("palm_contact","sdf_inside"))
                        if min(a,b)>1e-8:
                            branches[axis] = dict(palm=a,inside=b,weighted_ratio=LOSS["palm_contact"]*a/(LOSS["sdf_inside"]*b))
                    if len(branches)==4:
                        ratios.append(dict(mode=mode,batch=n,offset=list(offset),branches=branches,
                                           ids=[e["item"]["row"].id for e in entries]))
                if len(ratios)>=2 and all(len(g)==4 for g in best.values()):
                    break
            else:
                continue
            break
    finally:
        with torch.no_grad():
            layer.bias.copy_(saved)
    passed = len(ratios)>=2 and all({"xy","rotation"}<=g.keys() for g in best.values()) and all(
        median(x["branches"][k]["weighted_ratio"] for x in ratios)<=cuts["penetration_palm_ratio_max"]
        for k in cuts["gradient_ratio_gate_branches"])
    return dict(best=best,ratios=ratios,passed=passed)


def diagnose(res, training, seed, count=6):
    model = res.decoder.eval()
    batches = batch_sampler(training,Random(seed))
    result = []
    for n in range(count):
        entries = next(batches)
        total,terms = training_loss(model,res,entries)
        vectors = {}
        for key,weight in dict(LOSS,total=1.).items():
            x = total if key=="total" else terms[key]
            if not x.requires_grad:
                raise ValueError("Detached loss: "+key)
            g = torch.autograd.grad(x,tuple(model.mapping.parameters()),retain_graph=True)
            v = torch.cat([t.flatten() for t in g])
            if not v.isfinite().all():
                raise ValueError(key)
            vectors[key] = v * weight
            result.append(dict(batch=n,term=key,raw=x.item(),weighted=x.item()*weight,
                               parameter_norm=v.norm().item(),weighted_norm=vectors[key].norm().item(),
                               state="active" if v.norm()>0 else "zero_gradient" if x.item() else "inactive",
                               **norms(*g[-2:])))
        for a,b in (("palm_contact","sdf_inside"),("palm_contact","sdf_buffer"),
                    ("rail_wrist_xy","rail_wrist_rotation"),("palm_contact","total"),
                    ("second_palm_ceiling","total"),("sdf_inside","total")):
            x,y = vectors[a],vectors[b]
            denom = float(x.norm()*y.norm())
            result.append(dict(batch=n,term=a+"/"+b,cosine=float(x@y)/denom if denom else None,
                               denominator=denom))
    return result
