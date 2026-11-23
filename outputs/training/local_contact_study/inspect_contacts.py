"""Measure the two learned contact heads on held-out pose families."""
import argparse

import torch

from local_data import captures, engine, starts, MODES
from assess_local import stage_path, load_checkpoint
from contact_model import contact_targets, with_geometry
from direct_model import digest, read, write


@torch.no_grad()
def assess(stage):
    root = stage_path(stage)
    folder = root/"results"
    choice_path = folder/"selection.json"
    choice = read(choice_path)
    runtime, source, norm, locator = engine()
    prior = starts()
    phase = "val" if stage=="pilot" else "blind"
    bare = captures(runtime,locator,((root,phase),))[0][0]
    flags, mask, targets, valid = contact_targets(bare)
    data = with_geometry(bare)
    output = {}
    for key in MODES[2:]:
        output[key] = {}
        for row in choice["modes"][key]["trials"]:
            model = load_checkpoint(source,runtime,norm,prior,root,row)
            outputs = [model.predict(x) for x in data.tokens.split(16)]
            probabilities = torch.cat([x[1] for x in outputs]).sigmoid()
            xyz = torch.cat([x[2] for x in outputs])
            correct = (probabilities >= .5) == flags.bool()
            pos,neg = mask & flags.bool(),mask & ~flags.bool()
            stats = dict(pos=int(pos.sum()), neg=int(neg.sum()),
                         pos_recall=float(correct[pos].float().mean()), neg_recall=float(correct[neg].float().mean()),
                         brier=float(((probabilities-flags).square())[mask].mean()),
                         estimated_region_error_mm=[float(((xyz[:,i]-targets[:,i]).norm(dim=-1)[valid[:,i]]*1000).mean())
                                                     for i in range(6)])
            output[key][str(row["seed"])]=stats
            print(key,row["seed"],stats,flush=True)
    write(folder/"contact_heads.json",dict(split=phase,selection_sha256=digest(choice_path),results=output))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot","formal"))
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    assess(args.stage)
