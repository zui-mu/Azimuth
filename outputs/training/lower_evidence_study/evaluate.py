"""Evaluate measured RGB evidence and reference-only potential on held-out images."""
from pathlib import Path

import torch

from evidence_data import HEIGHT, HERE, digest, measurement, read
from pose_evidence import FURNITURE, MODES, RESULTS, archive, conditioned, dataset, final_model, load_locator, source_base
from assess_bench import checkpoint as previous_bench, support_summary
from assess_height import check_receipts
from direct_model import model_inputs, write
import train_direct as c


def summarize(rows):
    return dict(pose=c.summarize(rows),support=support_summary(rows),
                strict=sum(r["complete"] and r["planted"] for r in rows))


def measure_pose(runtime, model, normal, data):
    rows = [c.evaluate(runtime,model,normal,data,data.neutral,indices=[i])[0] for i in range(len(data.items))]
    for row, item in zip(rows,data.items,strict=True):
        predicted = dict(zip(archive.SIDES,row["metrics"]["feet_mm"],strict=True))
        row["planted"] = all(-.1<=predicted[side]<=5. for side in data.support[row["id"]])
        if item["row"].get("seat_height_mm"):
            row["height"] = item["row"]["seat_height_mm"]
    groups = sorted({r.get("height",r["asset"]) for r in rows})
    return dict(all=summarize(rows),groups={str(g):summarize([r for r in rows if r.get("height",r["asset"])==g])
                                            for g in groups},cases=rows)


def run():
    seal = RESULTS/"pose_selection.json"
    record = read(seal)
    prior = HEIGHT/"results/selection.json"
    locator_file = RESULTS/"locator_selection.json"
    assert record["locator_seal"]==digest(locator_file) and record["prior_seal"]==digest(prior)
    assert all(digest(HERE/name)==stamp for name,stamp in record["sealed"].items())
    locator = load_locator(read(locator_file))
    owner = read(prior)
    starts = {x["seed"]:x for x in owner["modes"]["C_control"]["trials"]}
    runtime,source,normal = model_inputs()
    crops = {split:dataset(runtime,locator,root,"blind") for split,root in
             (("blind",HERE),("paired_replay",HEIGHT),("furniture_replay",FURNITURE))}
    blind,_,_ = crops["blind"]
    receipt = record["receipts"]|owner["train_val_receipt"]
    check_receipts(blind,[entry[0] for entry in list(crops.values())[1:]],{"train_val_receipt":receipt})
    base = source_base(source,owner["modes"]["C_control"]["representative"])
    best_old = read(archive.HERE/"results/selection.json")["modes"]["bench_data"]["representative"]
    bench = previous_bench(source,best_old)
    models = {mode:final_model(source,group["representative"],starts[group["representative"]["seed"]])
              for mode,group in record["modes"].items()}
    results, optics = {},{}
    for split,(data,images,observed) in crops.items():
        optics[split] = {mode:measurement(images,signal) for mode,signal in observed.items()}
        active = {"C_control":(base,data),"previous_bench":(bench,data)}
        for mode in MODES:
            active[mode] = models[mode],conditioned(data,observed[mode])
        results[split] = {}
        for mode,(model,inputs) in active.items():
            measured = measure_pose(runtime,model,normal,inputs)
            results[split][mode] = measured
            print(split,mode,measured["all"],flush=True)
    historic = read(HEIGHT/"results/evaluation.json")["results"]["blind"]["C_control"]["cases"]
    for a,b in zip(historic,results["paired_replay"]["C_control"]["cases"],strict=True):
        assert all(a[key]==b[key] for key in ("id","look","collision_free","seat_supported","complete","planted"))
    rows = results["blind"]
    seeds = {}
    for mode in MODES:
        data,_,observed = crops["blind"]
        test = conditioned(data,observed[mode])
        check = record["modes"][mode]
        seeds[mode] = {}
        for trial in check["trials"]:
            seed = trial["seed"]
            out = rows[mode] if seed==check["representative"]["seed"] else measure_pose(
                runtime,final_model(source,trial,starts[seed]),normal,test)
            seeds[mode][str(seed)] = out["all"]
    gates = {}
    for mode in ("previous_locator","trained_locator"):
        a = rows[mode]["all"]
        p = a["pose"]
        gates[mode] = dict(all_physical=p["physical"]==p["total"],strict=a["strict"]>=.9*p["total"],
                           no_regression=all(results[split][mode]["all"]["strict"]>=results[split]["C_control"]["all"]["strict"]
                                             for split in ("paired_replay","furniture_replay")))
    passing = [mode for mode,g in gates.items() if all(g.values())]
    write(RESULTS/"evaluation.json",dict(results=results,landmarks=optics,seeds=seeds,gates=gates,
          selected=max(passing,key=lambda mode:rows[mode]["all"]["strict"],default=None),selection_sha256=digest(seal),
          blind_receipt=blind.receipt))
    print("qualification",gates,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()
