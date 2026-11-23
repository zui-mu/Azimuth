"""Evaluate new furniture separately and replay two earlier held-out sets."""
from types import SimpleNamespace

import torch

from mix_model import HERE,SEAT,RESULTS,MODES,capture,checkpoint,initial,starts,seat
from evidence_data import HEIGHT,measurement
from pose_evidence import FURNITURE,conditioned,load_locator,source_base
from follow_model import directed_pairs,sensitivity
from direct_model import digest,model_inputs,read,write
from assess_height import check_receipts
from train_mix import scores


def kind_for(data,item):
    return data.assets[item["row"]["furniture"]]["kind"]


def assess(runtime,model,norm,data,with_swap):
    result=seat.follow.metrics.measure_pose(runtime,model,norm,data)
    rows=result["cases"]
    kinds=sorted({kind_for(data,item) for item in data.items})
    result["kind"]={}
    for kind in kinds:
        picked=[i for i,item in enumerate(data.items) if kind_for(data,item)==kind]
        cohort=[rows[i] for i in picked]
        summary=scores(cohort,[data.items[i] for i in picked],data.support)
        summary["floating"]=sum(r["seat_gap_mm"] is not None and r["seat_gap_mm"]>5 for r in cohort)
        summary["penetrating_seat"]=sum(r["seat_gap_mm"] is not None and r["seat_gap_mm"]<-.1 for r in cohort)
        result["kind"][kind]=summary
    if with_swap:
        result["swap"]=sensitivity(runtime.body,model,norm,data,directed_pairs(data))
    return result


def run():
    path=RESULTS/"selection.json"
    locked=read(path)
    previous=SEAT/"results/selection.json"
    locator_path=seat.follow.EVIDENCE/"results/locator_selection.json"
    assert digest(previous)==locked["anchor_sha256"] and digest(locator_path)==locked["locator_sha256"]
    assert all(digest(HERE/file)==stamp for file,stamp in locked["sealed"].items())
    detector=load_locator(read(locator_path))
    runtime,source,norm=model_inputs()
    upstream=starts()
    baseline,base=upstream[-2:]
    models={"C_backbone":source_base(source,base),"seat_baseline":initial(source,baseline["seed"],upstream)}
    for mode,report in locked["modes"].items():
        models[mode]=checkpoint(source,report["representative"],upstream)
    datasets={name:capture(runtime,detector,root,"blind") for name,root in
              (("blind",HERE),("seat_replay",SEAT),("furniture_replay",FURNITURE))}
    sealed=locked["receipt"]|read(HEIGHT/"results/selection.json")["train_val_receipt"]
    check_receipts(datasets["blind"][0],[x[0] for x in tuple(datasets.values())[1:]],{"train_val_receipt":sealed})
    results={}
    for name,(data,_,readings) in datasets.items():
        formed=conditioned(data,readings["trained_locator"])
        results[name]={}
        for key,model in models.items():
            original=key=="C_backbone"
            result=assess(runtime,model,norm,data if original else formed,not original and name=="blind")
            results[name][key]=result
            print(name,key,[(kind,row["strict"],row["pose"]["physical"],row["pose"]["match_contact"],
                 row["lift_correct"],row["support"]["floor_hit"]) for kind,row in result["kind"].items()],flush=True)
    history=read(SEAT/"results/evaluation.json")["results"]
    for name,earlier in (("seat_replay","blind"),("furniture_replay","furniture_replay")):
        for key,old in (("C_backbone","C_backbone"),("seat_baseline","real_seat")):
            current=results[name][key]["cases"]
            prior=history[earlier][old]["cases"]
            assert all(all(a[field]==b[field] for field in ("id","look","planted","complete","collision_free","seat_supported"))
                       for a,b in zip(current,prior,strict=True))
    data,crops,readings=datasets["blind"]
    observed=readings["trained_locator"]
    test=conditioned(data,observed)
    optics={}
    for kind in ("bench","bed"):
        ids=[i for i,item in enumerate(data.items) if kind_for(data,item)==kind]
        cohort=SimpleNamespace(**{field:getattr(crops,field)[ids] for field in ("cameras","points","framed","visible")})
        optics[kind]=measurement(cohort,(observed[0][ids],observed[1][ids]))
    runs={}
    for mode in MODES:
        group=locked["modes"][mode]
        chosen=group["representative"]["seed"]
        runs[mode]={}
        for trial in group["trials"]:
            seed=trial["seed"]
            if seed==chosen:
                data_row=results["blind"][mode]
            else:
                data_row=assess(runtime,checkpoint(source,trial,upstream),norm,test,True)
            runs[mode][str(seed)]={name:data_row[name] for name in ("all","kind","swap")}
    gates={}
    for mode in MODES:
        measured=results["blind"][mode]["all"]
        pose=measured["pose"]
        gates[mode]=dict(physical=pose["physical"]==pose["total"],
            strict=measured["strict"]>=.9*pose["total"],
            replay=all(results[s][mode]["all"]["strict"]>=results[s]["C_backbone"]["all"]["strict"]
                       for s in ("seat_replay","furniture_replay")))
    viable=[mode for mode in MODES if all(gates[mode].values())]
    write(RESULTS/"evaluation.json",dict(results=results,optics=optics,seeds=runs,gates=gates,
          selected=max(viable,key=lambda m:results["blind"][m]["all"]["strict"],default=None),
          selection_sha256=digest(path),blind_receipt=data.receipt))
    print("qualification",gates,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()
