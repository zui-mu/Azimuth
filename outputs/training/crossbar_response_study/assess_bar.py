"""Lock validation choices and test the independent paired captures."""
import argparse

import torch

from bar_data import HERE, LOCAL, LOCK, RESULTS, captures, engine, frozen_source, parent
from bar_metrics import measure, ranking, short, summary
from bar_model import MODES, initialize
from assess_height import check_receipts
from assess_margin import evaluate as legacy_evaluate, brief
from contact_model import with_geometry
from direct_model import digest, read, write
from local_data import PRIOR


def lock():
    seal,_=parent()
    seeds=tuple(r["seed"] for r in seal["modes"]["B"]["trials"])
    table={}
    for group in MODES:
        rows=[read(RESULTS/group/f"seed_{seed}"/"train.json") for seed in seeds]
        assert all(r["parent_sha256"]==digest(LOCK) and r["data_sha256"]==digest(HERE/"prepared.json") for r in rows)
        for row in rows:
            assert digest(HERE/row["path"])==row["sha256"]
            assert digest(HERE/row["final_path"])==row["final_sha256"]
        table[group]=dict(trials=rows, representative=sorted(rows,key=lambda r:r["rank"])[1])
    for compared in zip(*(row["trials"] for row in table.values()),strict=True):
        assert len({(r["seed"],r["schedule"],r["initial_sha256"]) for r in compared})==1
    scripts={file:digest(HERE/file) for file in ("plan.md","bar_data.py","bar_metrics.py","bar_model.py",
                   "train_bar.py","assess_bar.py","audit.json","blind_data_validation.json")}
    write(RESULTS/"selection.json",dict(parent_sha256=digest(LOCK),prepared_sha256=digest(HERE/"prepared.json"),
          blind_sha256=digest(HERE/"captures/blind.json"),modes=table,scripts=scripts))
    print("nine trials locked",flush=True)


def load(runtime, source, norm, record, final=False):
    model,stamp=initialize(runtime,source,norm,record["seed"],record["mode"])
    tag="final_" if final else ""
    path=HERE/record[tag+"path"]
    assert stamp==record["initial_sha256"] and digest(path)==record[tag+"sha256"]
    model.head.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model.eval().requires_grad_(False)


def run():
    path=RESULTS/"selection.json"
    chosen=read(path)
    assert chosen["parent_sha256"]==digest(LOCK) and chosen["prepared_sha256"]==digest(HERE/"prepared.json")
    assert chosen["blind_sha256"]==digest(HERE/"captures/blind.json")
    assert all(digest(HERE/name)==sha for name,sha in chosen["scripts"].items())
    seal,parent_receipts=parent()
    runtime,source,norm,locator=engine()
    raw,historical,general=[x[0] for x in captures(runtime,locator,((HERE,"blind"),(LOCAL,"blind"),(PRIOR,"blind")))]
    check_receipts(raw,[historical,general],{"train_val_receipt":parent_receipts})
    blind,prior_blind,general=map(with_geometry,(raw,historical,general))
    seed_stats={}
    rep={}
    variant={}
    previous_rep=seal["modes"]["B"]["representative"]["seed"]
    for seed in (r["seed"] for r in seal["modes"]["B"]["trials"]):
        frozen,_=frozen_source(runtime,source,norm,seed,seal)
        baseline=measure(runtime,frozen,norm,blind,True)
        data={"previous_B":dict(selected=short(baseline),paired=baseline["paired"])}
        if seed==previous_rep:
            variant["previous_B"]=frozen
            rep["previous_B"]=baseline
        for mode in MODES:
            options=chosen["modes"][mode]
            row=next(r for r in options["trials"] if r["seed"]==seed)
            net=load(runtime,source,norm,row)
            metrics=measure(runtime,net,norm,blind,True)
            tail=measure(runtime,load(runtime,source,norm,row,True),norm,blind) if row["step"]!=240 else metrics
            data[mode]=dict(selected=short(metrics),pair=metrics["paired"],equal_steps=short(tail),
                            equal_step_pair=tail["paired"],step=row["step"])
            if seed==options["representative"]["seed"]:
                variant[mode]=net
                rep[mode]=metrics
        seed_stats[str(seed)]=data
        print("blind",seed,{name:v["selected"] for name,v in data.items()},flush=True)
    replay={}
    for label,cohort in (("previous_paired",prior_blind),("different_furniture",general)):
        replay[label]={}
        for mode,model in variant.items():
            replay[label][mode]=summary(measure(runtime,model,norm,cohort)) if label=="previous_paired" else brief(
                                            legacy_evaluate(runtime,model,norm,cohort))
        print(label,{k:(v["all"]["all_requirements"] if label=="previous_paired" else v["joint"])
                     for k,v in replay[label].items()},flush=True)
    gates={}
    for mode in MODES:
        stats=rep[mode]["all"]
        n=stats["pose"]["total"]
        gates[mode]=dict(physical=stats["pose"]["physical"]==n, joint=stats["all_requirements"]>=.9*n,
            near=rep[mode]["paired"]["conflict"]["both_joint"]>rep["previous_B"]["paired"]["conflict"]["both_joint"],
            replay=(replay["previous_paired"][mode]["all"]["all_requirements"]>=replay["previous_paired"]["previous_B"]["all"]["all_requirements"]
                and replay["different_furniture"][mode]["joint"]>=replay["different_furniture"]["previous_B"]["joint"]))
    write(RESULTS/"evaluation.json",dict(selection_sha256=digest(path),blind_receipt=raw.receipt,seeds=seed_stats,
          representatives=rep,replay=replay,gates=gates))
    print("gates",gates,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("lock","assess"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    (lock if args.action=="lock" else run)()
