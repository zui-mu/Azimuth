"""Change only the branch's RGB-derived lower evidence in a fixed inference packet."""
import torch

from evidence_data import HEIGHT, HERE, digest, read
from pose_evidence import RESULTS, conditioned, dataset, final_model, load_locator
from direct_model import decode, model_inputs, write
from train_direct import fk

ANKLES_AND_FEET = (7,8,10,11)


@torch.no_grad()
def measure():
    selection = RESULTS/"pose_selection.json"
    sealed = read(selection)
    verdict = read(RESULTS/"evaluation.json")
    assert digest(selection)==verdict["selection_sha256"]
    old = read(HEIGHT/"results/selection.json")["modes"]["C_control"]["trials"]
    locator = load_locator(read(RESULTS/"locator_selection.json"))
    runtime,source,normal = model_inputs()
    data,_,signals = dataset(runtime,locator,HERE,"blind")
    order = {(r["row"]["id"],r["look"]):i for i,r in enumerate(data.items)}
    indices, swaps = [],[]
    for (case,look),i in order.items():
        stem,tag = case.rsplit("_",1)
        if tag in ("left","right"):
            donor = order[stem+("_right" if tag=="left" else "_left"),look]
            assert data.items[i]["records"]==data.items[donor]["records"]
            assert data.items[i]["row"]["furniture"]==data.items[donor]["row"]["furniture"]
            indices.append(i)
            swaps.append(donor)
    assert len(indices)==24
    truth = (data.joints[swaps][:,ANKLES_AND_FEET]-data.joints[indices][:,ANKLES_AND_FEET])*1000.
    reports = {}
    for mode,group in sealed["modes"].items():
        saved = group["representative"]
        model = final_model(source,saved,next(row for row in old if row["seed"]==saved["seed"]))
        xy,score = signals[mode]
        new_xy,new_score = xy.clone(),score.clone()
        new_xy[indices] = xy[swaps]
        new_score[indices] = score[swaps]
        q,t,_ = decode(model,conditioned(data,(xy,score)).tokens[indices],normal)
        q2,t2,_ = decode(model,conditioned(data,(new_xy,new_score)).tokens[indices],normal)
        original = fk(runtime.body,q,t)[:,ANKLES_AND_FEET]
        changed = fk(runtime.body,q2,t2)[:,ANKLES_AND_FEET]
        movement = (changed-original)*1000.
        along = (movement*truth).sum(-1)/truth.norm(dim=-1).clamp_min(1e-4)
        reports[mode] = dict(mean_movement_mm=float(movement.norm(dim=-1).mean()),
                             median_movement_mm=float(movement.norm(dim=-1).median()),
                             mean_toward_reference_difference_mm=float(along.mean()),
                             mean_vertical_movement_mm=float(movement[...,2].abs().mean()))
    evidence = dict(inferences=len(indices),mean_reference_difference_mm=float(truth.norm(dim=-1).mean()),results=reports)
    write(RESULTS/"sensitivity.json",evidence)
    print(evidence)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    measure()
