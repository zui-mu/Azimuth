"""Evaluate normal RGB reconstruction and matched lower-evidence swaps."""
import torch

from follow_model import HERE, EVIDENCE, RESULTS, MODES, capture, directed_pairs, checkpoint, metrics, prior_model, sensitivity, sources
from pose_evidence import FURNITURE, conditioned, load_locator, source_base
from evidence_data import HEIGHT, digest, read
from assess_height import check_receipts
from direct_model import model_inputs, write


def side_report(data, evaluated):
    rows = evaluated["cases"]
    selected = [r for item,r in zip(data.items,rows,strict=True) if item["row"]["action"] in ("left","right")]
    correct = sum((1. if r["action"]=="left" else -1.)*
                  (r["metrics"]["feet_mm"][0]-r["metrics"]["feet_mm"][1])>=8. for r in selected)
    grounded = [row for item,row in zip(data.items,rows,strict=True)
                if item["row"]["action"] in ("base","reach")]
    return dict(correct_lifted_side=correct,lift_inputs=len(selected),
                both_planted=sum(row["planted"] for row in grounded),ground_inputs=len(grounded))


def measures(runtime,model,norm,data,evidence):
    result = metrics.measure_pose(runtime,model,norm,data)
    result["feet"] = side_report(data,result)
    if evidence:
        result["swap"] = sensitivity(runtime.body,model,norm,data,directed_pairs(data))
    return result


def run():
    path = RESULTS/"selection.json"
    record = read(path)
    previous = EVIDENCE/"results/pose_selection.json"
    locator_path = EVIDENCE/"results/locator_selection.json"
    old_height = HEIGHT/"results/selection.json"
    assert digest(previous)==record["pose_seal"] and digest(locator_path)==record["locator_seal"]
    assert digest(old_height)==record["previous_height_sha256"]
    assert all(digest(HERE/name)==sha for name,sha in record["sealed"].items())
    locator = load_locator(read(locator_path))
    runtime,source,norm = model_inputs()
    original,starts,unmodified,plain = sources()
    seeds = {mode:entry["representative"]["seed"] for mode,entry in record["modes"].items()}
    models = {"C_backbone":source_base(source,plain),"previous_head":prior_model(
        source,unmodified,starts[unmodified["seed"]],False)}
    for mode,seed in seeds.items():
        models[mode] = checkpoint(source,record["modes"][mode]["representative"],original[seed],starts[seed],mode)
    splits = {name:capture(runtime,locator,root,"blind") for name,root in
              (("blind",HERE),("paired_replay",EVIDENCE),("furniture_replay",FURNITURE))}
    renew,_,_ = splits["blind"]
    receipt = record["receipt"]|read(old_height)["train_val_receipt"]
    check_receipts(renew,[a[0] for a in tuple(splits.values())[1:]],{"train_val_receipt":receipt})
    results = {}
    for split,(data,_,observed) in splits.items():
        revised = conditioned(data,observed["trained_locator"])
        results[split] = {}
        for mode,model in models.items():
            use_rgb = (mode=="C_backbone")
            result = measures(runtime,model,norm,data if use_rgb else revised,split=="blind" and not use_rgb)
            results[split][mode] = result
            print(split,mode,"motion and contact",result["all"]["pose"]["match_contact"],
                  "physical",result["all"]["pose"]["physical"],"strict",result["all"]["strict"],
                  result.get("swap",{}),result["feet"],flush=True)
    historic = read(EVIDENCE/"results/evaluation.json")["results"]
    for split, key in (("paired_replay","blind"),("furniture_replay","furniture_replay")):
        for mode, name in (("C_backbone","C_control"),("previous_head","trained_locator")):
            for a,b in zip(results[split][mode]["cases"],historic[key][name]["cases"],strict=True):
                assert all(a[field]==b[field] for field in ("id","look","collision_free","seat_supported","complete","planted"))
    blind = results["blind"]
    data,_,observed = splits["blind"]
    test = conditioned(data,observed["trained_locator"])
    seed_results = {}
    for mode in MODES:
        seed_results[mode] = {}
        for row in record["modes"][mode]["trials"]:
            seed = row["seed"]
            if seed==seeds[mode]:
                result = blind[mode]
            else:
                model = checkpoint(source,row,original[seed],starts[seed],mode)
                result = measures(runtime,model,norm,test,True)
            seed_results[mode][str(seed)] = {key:result[key] for key in ("all","feet","swap")}
    gates = {}
    for mode in MODES:
        a = blind[mode]["all"]
        p = a["pose"]
        gates[mode] = dict(all_physical=p["physical"]==p["total"],strict=a["strict"]>=.9*p["total"],
                           replay=all(results[s][mode]["all"]["strict"]>=results[s]["C_backbone"]["all"]["strict"]
                                      for s in ("paired_replay","furniture_replay")))
    choices = [name for name in MODES if all(gates[name].values())]
    write(RESULTS/"evaluation.json",dict(results=results,seeds=seed_results,gates=gates,
          selected=max(choices,key=lambda mode:blind[mode]["all"]["strict"],default=None),selection_sha256=digest(path),
          blind_receipt=renew.receipt))
    print("qualification",gates,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()
