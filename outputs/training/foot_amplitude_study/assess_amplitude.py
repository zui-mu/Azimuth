"""Measure lifted heights, support, and full meshes on locked photo triplets."""
import torch

from amplitude_model import HERE,MIX,RESULTS,MODES,beginnings,capture,checkpoint,mix,start
from evidence_data import HEIGHT
from pose_evidence import FURNITURE,conditioned,load_locator,source_base
from direct_model import digest,model_inputs,read,write
from follow_model import directed_pairs,sensitivity
from assess_height import check_receipts
from assess_seat import swapped_contact
from train_amplitude import summary


def measure(runtime,model,norm,data,swap):
    result=mix.seat.follow.metrics.measure_pose(runtime,model,norm,data)
    rows=result["cases"]
    assert all((r["id"],r["look"])==(item["row"]["id"],item["look"])
               for r,item in zip(rows,data.items,strict=True))
    result["all"].update(summary(rows,data.items,data.support))
    kinds={name:[] for name in sorted({a["kind"] for a in data.assets.values()})}
    for i,item in enumerate(data.items):
        kinds[data.assets[item["row"]["furniture"]]["kind"]].append(i)
    result["kind"]={}
    for kind,indices in kinds.items():
        cohort=[rows[i] for i in indices]
        result["kind"][kind]=summary(cohort,[data.items[i] for i in indices],data.support)
    if swap:
        result["swap"]=sensitivity(runtime.body,model,norm,data,directed_pairs(data))
        result["swap_contact"]=swapped_contact(runtime,model,norm,data,result)
    return result


def run():
    path=RESULTS/"selection.json"
    locked=read(path)
    upstream=MIX/"results/selection.json"
    locator_path=mix.seat.follow.EVIDENCE/"results/locator_selection.json"
    assert digest(upstream)==locked["parent_sha256"] and digest(locator_path)==locked["locator_sha256"]
    assert all(digest(HERE/p)==stamp for p,stamp in locked["sealed"].items())
    locator=load_locator(read(locator_path))
    runtime,source,norm=model_inputs()
    starts=beginnings()
    rep=starts[2]["mixed"]["representative"]
    models={"C_backbone":source_base(source,starts[1][-1]),
            "previous_mixed":start(source,rep["seed"],starts),
            "previous_floor":mix.checkpoint(source,starts[2]["mixed_floor"]["representative"],starts[1])}
    for key,g in locked["modes"].items():
        models[key]=checkpoint(source,g["representative"],starts)
    sets={name:capture(runtime,locator,root,"blind") for name,root in
          (("blind",HERE),("mixed_replay",MIX),("seat_replay",mix.SEAT),("furniture_replay",FURNITURE))}
    checked=locked["receipt"]|read(HEIGHT/"results/selection.json")["train_val_receipt"]
    check_receipts(sets["blind"][0],[d[0] for d in tuple(sets.values())[1:]],{"train_val_receipt":checked})
    results={}
    for split,(data,_,obs) in sets.items():
        actual=conditioned(data,obs["trained_locator"])
        results[split]={}
        for key,model in models.items():
            bare=key=="C_backbone"
            row=measure(runtime,model,norm,data if bare else actual,not bare and split=="blind")
            results[split][key]=row
            print(split,key,[(k,g["all_requirements"],g["pose"]["physical"],g["lift_correct"],
                  round(g["raised_height_mae_mm"],2),g["support"]["floor_hit"]) for k,g in row["kind"].items()],flush=True)
    previous=read(MIX/"results/evaluation.json")["results"]
    for current,old in (("mixed_replay","blind"),("seat_replay","seat_replay"),("furniture_replay","furniture_replay")):
        for key,tag in (("C_backbone","C_backbone"),("previous_mixed","mixed"),("previous_floor","mixed_floor")):
            for a,b in zip(results[current][key]["cases"],previous[old][tag]["cases"],strict=True):
                assert all(a[p]==b[p] for p in ("id","look","planted","complete","collision_free","seat_supported"))
    data,_,observed=sets["blind"]
    test=conditioned(data,observed["trained_locator"])
    seed_results={}
    for key,g in locked["modes"].items():
        seed_results[key]={}
        for record in g["trials"]:
            seed=record["seed"]
            x=results["blind"][key] if seed==g["representative"]["seed"] else measure(
                runtime,checkpoint(source,record,starts),norm,test,True)
            seed_results[key][str(seed)]={f:x[f] for f in ("all","kind","swap")}
            seed_results[key][str(seed)]["swap_contact"]={k:v for k,v in x["swap_contact"].items() if k!="cases"}
    gates={}
    for key in MODES:
        g=results["blind"][key]["all"]
        n=g["pose"]["total"]
        gates[key]=dict(physical=g["pose"]["physical"]==n,joint=g["all_requirements"]>=.90*n,
            replay=all(results[phase][key]["all"]["all_requirements"]>=results[phase]["previous_mixed"]["all"]["all_requirements"]
                       for phase in ("mixed_replay","seat_replay","furniture_replay")))
    choices=[key for key,scores in gates.items() if all(scores.values())]
    write(RESULTS/"evaluation.json",dict(results=results,seeds=seed_results,gates=gates,
          selected=max(choices,key=lambda k:results["blind"][k]["all"]["all_requirements"],default=None),
          selection_sha256=digest(path),blind_receipt=data.receipt))
    print("qualification",gates,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()
