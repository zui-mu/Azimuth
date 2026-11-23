"""Measure unchanged one-pass outputs and both variants of each held-out swap."""
import torch

from seat_supervision import HERE, PARENT, RESULTS, MODES, follow, candidate, capture, load_start, source_states
from evidence_data import BASE, FEATURES, HEIGHT, digest, read
from pose_evidence import FURNITURE, archive, conditioned, load_locator, source_base
from direct_model import decode, model_inputs, write
from assess_height import check_receipts
from assess_follow import side_report


@torch.no_grad()
def swapped_contact(runtime,model,norm,data,normal):
    pairs = follow.directed_pairs(data)
    source,donor = pairs.unbind(dim=-1)
    tokens = torch.cat((data.tokens[source,...,:FEATURES],data.tokens[donor,...,FEATURES:]),dim=-1)
    q,t,_ = decode(model,tokens,norm)
    variants = []
    for i,(a,b) in enumerate(pairs.tolist()):
        desired = data.items[b]["row"]
        asset = data.assets[desired["furniture"]]
        measured,_ = runtime.measurement(q[i],t[i],asset)
        seat = BASE.seat_gap(measured)
        feet = BASE.foot_heights(measured)
        clear = BASE.clear(measured)
        supported = seat is not None and -.1<=seat<=5.
        grounded = all(-.1<=float(feet[archive.SIDES.index(side)])<=5.
                       for side in data.support[desired["id"]])
        original = normal["cases"][a]
        both_seats = original["seat_supported"] and supported
        both_physical = both_seats and original["collision_free"] and clear
        other = 0 if desired["action"]=="left" else 1
        variants.append(dict(id=original["id"],look=original["look"],donor=desired["id"],
            height=original["height"],seat_gap_mm=seat,seat_supported=supported,both_seats=both_seats,
            floor_mm=measured["ground_penetration_mm"],collision_free=clear,both_physical=both_physical,
            both_support=grounded and original["planted"],
            swapped_lift_correct=float(feet[other]-feet[1-other])>=8.))
    result = {key:sum(x[key] for x in variants) for key in ("both_seats","both_physical","both_support","swapped_lift_correct")}
    return dict(**result,count=len(variants),cases=variants)


def measures(runtime,model,norm,data,diagnostic):
    normal = follow.metrics.measure_pose(runtime,model,norm,data)
    normal["feet"] = side_report(data,normal)
    rows = normal["cases"]
    normal["seat_failure"] = dict(floating=sum(r["seat_gap_mm"] is not None and r["seat_gap_mm"]>5. for r in rows),
        below=sum(r["seat_gap_mm"] is not None and r["seat_gap_mm"]<-.1 for r in rows),
        outside=sum(r["seat_gap_mm"] is None for r in rows))
    if diagnostic:
        normal["swap"] = follow.sensitivity(runtime.body,model,norm,data,follow.directed_pairs(data))
        normal["swap_contact"] = swapped_contact(runtime,model,norm,data,normal)
    return normal


def run():
    path = RESULTS/"selection.json"
    selected=read(path)
    old = PARENT/"results/selection.json"
    locator_path = follow.EVIDENCE/"results/locator_selection.json"
    assert digest(old)==selected["previous_sha256"] and digest(locator_path)==selected["locator_sha256"]
    assert all(digest(HERE/name)==sha for name,sha in selected["sealed"].items())
    locator=load_locator(read(locator_path))
    runtime,source,norm = model_inputs()
    states,heads,bases,preceding,base = source_states()
    masked = read(old)["modes"]["paired_masked"]["representative"]
    models = {"C_backbone":source_base(source,base),"previous_paired":load_start(source,preceding["seed"],states,heads,bases),
              "previous_masked":follow.checkpoint(source,masked,heads[masked["seed"]],bases[masked["seed"]],"paired_masked")}
    for mode,group in selected["modes"].items():
        models[mode] = candidate(source,group["representative"],states,heads,bases)
    splits = {name:capture(runtime,locator,root,"blind") for name,root in
              (("blind",HERE),("previous_replay",PARENT),("furniture_replay",FURNITURE))}
    check_receipts(splits["blind"][0],[part[0] for part in list(splits.values())[1:]],
                   {"train_val_receipt":selected["receipt"]|read(HEIGHT/"results/selection.json")["train_val_receipt"]})
    measured = {}
    for name,(data,_,signal) in splits.items():
        supplied = conditioned(data,signal["trained_locator"])
        measured[name] = {}
        for mode,model in models.items():
            rgb = mode=="C_backbone"
            row = measures(runtime,model,norm,data if rgb else supplied,name=="blind" and not rgb)
            measured[name][mode] = row
            print(name,mode,row["all"]["pose"]["physical"],row["all"]["pose"]["match_contact"],row["all"]["strict"],
                  row["seat_failure"],row.get("swap",{}),flush=True)
    historical=read(PARENT/"results/evaluation.json")["results"]
    for name,key in (("previous_replay","blind"),("furniture_replay","furniture_replay")):
        for current,previous in (("C_backbone","C_backbone"),("previous_paired","paired"),
                                 ("previous_masked","paired_masked")):
            for a,b in zip(measured[name][current]["cases"],historical[key][previous]["cases"],strict=True):
                assert all(a[f]==b[f] for f in ("id","look","planted","complete","collision_free","seat_supported"))
    new = measured["blind"]
    data,_,signals = splits["blind"]
    test = conditioned(data,signals["trained_locator"])
    seeds = {}
    for mode,group in selected["modes"].items():
        seeds[mode] = {}
        current = group["representative"]["seed"]
        for trial in group["trials"]:
            seed = trial["seed"]
            if seed==current:
                row = new[mode]
            else:
                model = candidate(source,trial,states,heads,bases)
                row = measures(runtime,model,norm,test,True)
            swap_contact = {key:value for key,value in row["swap_contact"].items() if key!="cases"}
            seeds[mode][str(seed)] = {f:row[f] for f in ("all","feet","seat_failure","swap")}
            seeds[mode][str(seed)]["swap_contact"] = swap_contact
    gates = {}
    for mode in MODES:
        row = new[mode]["all"]
        p = row["pose"]
        gates[mode] = dict(all_physical=p["physical"]==p["total"],strict=row["strict"]>=.9*p["total"],
            replay=all(measured[name][mode]["all"]["strict"]>=measured[name]["C_backbone"]["all"]["strict"]
                       for name in ("previous_replay","furniture_replay")))
    passing = [mode for mode,flags in gates.items() if all(flags.values())]
    write(RESULTS/"evaluation.json",dict(results=measured,seeds=seeds,gates=gates,
          selected=max(passing,key=lambda mode:new[mode]["all"]["strict"],default=None),selection_sha256=digest(path),
          blind_receipt=splits["blind"][0].receipt))
    print("qualification",gates,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()
