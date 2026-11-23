"""Check the original mesh and all locked interventions on matched held-out views."""
from pathlib import Path
from statistics import mean

import torch

from height_model import MODES, LowerPose, archive
from train_height import HERE, HEIGHTS, RESULTS, capture
from direct_model import DirectPose, digest, loaded, model_inputs, read, write
from assess_direct import paired_interval
from assess_bench import replay as previous_furniture, checkpoint as previous_bench_checkpoint, support_summary
import train_direct as c


def checked_checkpoint(source, entry, lower):
    file = HERE/entry["path"]
    assert digest(file)==entry["sha256"]
    base = DirectPose(source,True)
    model = LowerPose(base) if lower else base
    model.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
    return model.eval()


def check_receipts(new,old_data,choice):
    for phase in old_data:
        archive.verify_disjoint(new,phase)
    seen = (set(),set(),set(),set())
    for file, stamp in choice["train_val_receipt"].items():
        p = Path(file)
        assert digest(p)==stamp,p
        if p.name=="pose.npz":
            seen[1].add(stamp)
        elif p.name=="furniture.json":
            seen[2].add(str(read(p)["collision_boxes"]))
        elif p.name=="cameras.json":
            seen[3].update(str((cam["K"],cam["R"],cam["t"])) for cam in read(p))
        elif p.parent.name=="references" and p.name in ("train.json","val.json"):
            seen[0].update(row["family"] for row in read(p)["examples"])
    assert all(not (a&b) for a,b in zip(archive.partitions(new),seen,strict=True))


def counts(rows):
    return dict(pose=c.summarize(rows),support=support_summary(rows),
                strict=sum(row["complete"] and row["planted"] for row in rows))


def height_responses(rows, data):
    grouped = {}
    for row, item in zip(rows,data.items,strict=True):
        tag = item["row"]["pair"]
        height = item["row"]["seat_height_mm"]
        grouped.setdefault((tag,row["look"]),{})[height] = (row,item)
    errors, actual, expected = [], [], []
    for pairs in grouped.values():
        assert set(pairs)==set(HEIGHTS)
        low,source = pairs[HEIGHTS[0]]
        high,target = pairs[HEIGHTS[-1]]
        assert source["records"]==target["records"]
        for side in low["planted_sides"]:
            k = archive.SIDES.index(side)
            prediction = (high["metrics"]["feet_mm"][k]-HEIGHTS[-1])-(low["metrics"]["feet_mm"][k]-HEIGHTS[0])
            true = (target["row"]["height_mm"][side]-HEIGHTS[-1])-(source["row"]["height_mm"][side]-HEIGHTS[0])
            actual.append(prediction)
            expected.append(true)
            errors.append(abs(prediction-true))
    return dict(prediction_mm=mean(actual),truth_mm=mean(expected),mae_mm=mean(errors),planted_foot_pairs=len(errors))


def evaluate(runtime,model,normal,data,paired):
    rows = [c.evaluate(runtime,model,normal,data,data.neutral,indices=[i])[0] for i in range(len(data.items))]
    for row,item in zip(rows,data.items,strict=True):
        observed = dict(zip(archive.SIDES,row["metrics"]["feet_mm"],strict=True))
        row["planted_sides"] = data.support[row["id"]]
        row["planted"] = all(-.1 <= observed[side] <= 5. for side in row["planted_sides"])
        if paired:
            row["height"] = item["row"]["seat_height_mm"]
            row["family"] = item["row"]["pair"].rsplit("_",1)[0]
    report = dict(all=counts(rows),cases=rows)
    if paired:
        report["height"] = {str(h):counts([r for r in rows if r["height"]==h]) for h in HEIGHTS}
        report["response"] = height_responses(rows,data)
    else:
        report["asset"] = {asset:counts([r for r in rows if r["asset"]==asset]) for asset in data.assets}
    return report


def run():
    path = RESULTS/"selection.json"
    choice = read(path)
    prior = archive.ORIGINAL/"results/selection.json"
    assert digest(prior)==choice["source_sha256"]
    for file,stamp in choice["sealed"].items():
        assert digest(HERE/file)==stamp
    runtime,source,normal = model_inputs()
    datasets = {"blind":capture(runtime,"blind"), "bench_replay":archive.bench_capture(runtime,"blind"),
                "furniture_replay":previous_furniture(runtime)}
    check_receipts(datasets["blind"],list(datasets.values())[1:],choice)
    old_bench = read(archive.HERE/"results/selection.json")["modes"]
    models = {"original_C":loaded(source,read(prior)["results"]["C"]["representative"],"C"),
              "previous_old_data":previous_bench_checkpoint(source,old_bench["original_data"]["representative"]),
              "previous_bench_data":previous_bench_checkpoint(source,old_bench["bench_data"]["representative"])}
    for name,configuration in MODES.items():
        models[name] = checked_checkpoint(source,choice["modes"][name]["representative"],configuration[1])
    results = {}
    for split,data in datasets.items():
        results[split] = {}
        for name,model in models.items():
            result = evaluate(runtime,model,normal,data,split=="blind")
            results[split][name] = result
            print(split,name,result["all"],flush=True)
    old_results=read(archive.HERE/"results/evaluation.json")
    for split,key in (("bench_replay","blind"),("furniture_replay","regression")):
        for new_key,old_key in (("original_C","C"),("previous_old_data","original_data"),("previous_bench_data","bench_data")):
            for a,b in zip(results[split][new_key]["cases"],old_results[key][old_key]["cases"],strict=True):
                assert all(a[k]==b[k] for k in ("id","look","complete","planted","collision_free","seat_supported"))
    blind = results["blind"]
    seeds = {}
    for mode,configuration in MODES.items():
        saved = choice["modes"][mode]
        representative = saved["representative"]["seed"]
        seeds[mode] = {}
        for entry in saved["trials"]:
            seed = entry["seed"]
            if seed == representative:
                stats = blind[mode]
            else:
                model = checked_checkpoint(source,entry,configuration[1])
                stats = evaluate(runtime,model,normal,datasets["blind"],True)
            seeds[mode][str(seed)] = {key:stats[key] for key in ("all","height","response")}
    paired = {name:{field:paired_interval(blind["C_control"]["cases"],blind[name]["cases"],field)
                    for field in ("action","contact","both")} for name in ("seat","lower","both")}
    gates = {}
    for mode in MODES:
        record = blind[mode]["all"]
        metrics = record["pose"]
        gates[mode] = dict(all_physical=metrics["physical"]==metrics["total"],
                          strict=record["strict"]>=.90*metrics["total"],
                          at_least_original_on_replays=all(results[split][mode]["all"]["strict"]>=
                                results[split]["original_C"]["all"]["strict"] for split in
                                ("bench_replay","furniture_replay")))
    passing = [mode for mode in MODES if all(gates[mode].values())]
    write(RESULTS/"evaluation.json",dict(results=results,gates=gates,paired=paired,seeds=seeds,
          selected=max(passing,key=lambda mode:blind[mode]["all"]["strict"],default=None),
          weights_sha256=digest(path),blind_receipt=datasets["blind"].receipt))
    print("qualification",gates,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()
