"""Measure whether the learned response follows the paired reference in train and validation."""
import torch

from bar_data import HERE, RESULTS, engine, training_data, matched, frozen_source
from bar_model import MODES, paired_displacement
from assess_bar import load
from direct_model import decode, digest, read, write
import train_direct as core


@torch.no_grad()
def analyze(runtime,model,norm,data,pairs):
    deltas, targets = [], []
    for pair in pairs.split(16):
        ids = pair.T.flatten()
        q,t,_=decode(model,data.tokens[ids,:3],norm)
        predicted=core.fk(runtime.body,q,t)
        deltas.append(paired_displacement(predicted))
        targets.append(paired_displacement(data.joints[ids]))
    predicted=torch.cat(deltas)
    target=torch.cat(targets)
    return dict(count=len(target),error_mm=float((predicted-target).norm(dim=-1).mean()*1000),
        target_mm=float(target.norm(dim=-1).mean()*1000),move_mm=float(predicted.norm(dim=-1).mean()*1000),
        positive=int(((predicted*target).sum((1,2))>0).sum()))


def main():
    runtime,source,norm,_=engine()
    weights=RESULTS/"selection.json"
    chosen=read(weights)
    train,val=training_data(runtime)
    pairs={key:matched(d)["conflict"] for key,d in (("train",train),("validation",val))}
    results={}
    for original in chosen["modes"]["control"]["trials"]:
        seed=original["seed"]
        old,_=frozen_source(runtime,source,norm,seed)
        models={"previous_B":old}
        for mode in MODES:
            row=next(r for r in chosen["modes"][mode]["trials"] if r["seed"]==seed)
            models[mode]=load(runtime,source,norm,row,True)
        values={key:{name:analyze(runtime,m,norm,d,pairs[name])
                 for name,d in (("train",train),("validation",val))} for key,m in models.items()}
        results[str(seed)]=values
        print(seed,values,flush=True)
    write(HERE/"fit_diagnosis.json",dict(selection_sha256=digest(weights), camera_indices=[0,1,2], results=results))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
