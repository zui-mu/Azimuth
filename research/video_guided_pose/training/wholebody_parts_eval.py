"""Use the locked baseline and one selected residual in a six-pose P5D comparison."""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from azimuth.body import load_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import check_hash
from ..geometry.wholebody import roster
from .l5_physics import frozen_scene
from .wholebody_eval import finish, score
from .wholebody_parts import seal_baseline, write_csv


def gate(rows, protocol):
    first={arm:{r["case"]:r for r in rows if r["arm"]==arm and r["phase"]=="first" and "mpjpe55_mm" in r}
           for arm in ("A","B")}
    final={arm:{r["case"]:r for r in rows if r["arm"]==arm and r["phase"]=="final"} for arm in ("A","B")}
    keys=sorted(first["A"].keys()&first["B"].keys())
    medians={}
    if keys:
        for phase,by_arm in (("first",first),("final",final)):
            fields={}
            for k in ("mpjpe55_mm","pelvis_mm","root_deg","pve_mm","cad_pairs","self_pairs"):
                matched=[(by_arm["A"][i][k],by_arm["B"][i][k]) for i in keys
                         if k in by_arm["A"].get(i,{}) and k in by_arm["B"].get(i,{})]
                if matched:
                    a,b=np.median(matched,axis=0)
                    fields[k]=dict(A=float(a),B=float(b),percent=float((b/a-1.)*100) if a else None)
            medians[phase]=fields
    improvements=sum(first["B"][i]["mpjpe55_mm"]<first["A"][i]["mpjpe55_mm"]-1.e-6 for i in keys)
    passes={arm:sorted(i for i,r in by_case.items() if r["status"]=="pass") for arm,by_case in final.items()}
    regressions=sorted(set(passes["A"])-set(passes["B"]))
    change=medians.get("first",{}).get("mpjpe55_mm",{}).get("percent")
    rules=protocol["gate"]
    promoted=(len(keys)==6 and improvements>=rules["min_improved"] and change is not None
              and change<=-rules["min_median_mpjpe55_percent"]
              and len(regressions)<=rules["max_certified_baseline_regressions"])
    return dict(denominator=6,paired_count=len(keys),first_improvements=improvements,medians=medians,
                pass_cases=passes,regressions=regressions,research_candidate=promoted)


def copy_arm_a(prior_case,folder,old_files):
    allow=("A/first/geometry.npz","A/first/pose.npz","A/final/geometry.npz","A/final/pose.npz",
           "A/final/runtime-physical.json","shared-contact-graph.json")
    for rel in allow:
        source=prior_case/rel
        check_hash(source,old_files[rel])
        path=folder/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        copyfile(source,path)


def compare(dataset,prior,run):
    seal_baseline(dataset,prior)
    protocol=read_json(run/"protocol.json")
    check_hash(run/"coverage.json",protocol["coverage_sha256"])
    for name,h in protocol["code"].items():
        check_hash(Path(name),h)
    cases,assets,shared=roster(dataset)
    selected=read_json(run/"selection/selection.json")
    check_hash(run/"weights.pt",selected["weights_sha256"])
    predictions=read_json(run/"selection/prediction-seal.json")
    old_files=read_json(prior/"evaluation/solution-seal.json")
    step=selected["selected"]["step"]
    name=f"step-{step:03d}"
    val=[c for c in cases if c["split"]=="validation"]
    for c in val:
        key=c["pose_id"]
        old_case=prior/"evaluation"/key
        folder=run/"evaluation"/key
        copy_arm_a(old_case,folder,{Path(p).as_posix():h for p,h in old_files[key].items()})
        chosen=run/"selection"/name/key
        issued=predictions[name][key]
        check_hash(chosen/"pose.npz",issued["pose_sha256"])
        check_hash(chosen/"geometry.npz",issued["mesh_sha256"])
        (folder/"B/first").mkdir(parents=True,exist_ok=False)
        for path in ("pose.npz","geometry.npz","prediction.json"):
            copyfile(chosen/path,folder/"B/first"/path)
        if step==0:
            for a,b in zip(load_pose(folder/"B/first/pose.npz"),load_pose(folder/"A/first/pose.npz"),strict=True):
                np.testing.assert_array_equal(a,b)
            (folder/"B/final").mkdir()
            for file in ("pose.npz","geometry.npz","runtime-physical.json"):
                copyfile(folder/"A/final"/file,folder/"B/final"/file)
    write_json(run/"evaluation/first-seal.json",{
        c["pose_id"]:{f"{arm}/{p}":sha256(run/"evaluation"/c["pose_id"]/arm/"first"/p)
                      for arm in ("A","B") for p in ("pose.npz","geometry.npz")} for c in val})
    scenes={}
    if step:
        for c in val:
            key=c["pose_id"]
            furniture=c["furniture_id"]
            if furniture not in scenes:
                scenes[furniture]=frozen_scene(assets[furniture],shared["template"])
            folder=run/"evaluation"/key
            receipt=read_json(prior/"runtime"/key/"runtime.json")
            axes=np.asarray(receipt["inputs"]["cameras"][0]["R"])[:2]
            graph=read_json(folder/"shared-contact-graph.json")
            finish(scenes[furniture],folder/"B/first/pose.npz",folder/"B/final",graph,axes,refine=True)
            print(key,"B",read_json(folder/"B/final/runtime-physical.json")["solver"]["status"],flush=True)
    solution={c["pose_id"]:{str(p.relative_to(f)):sha256(p) for p in sorted(f.rglob("*")) if p.is_file()}
              for c in val for f in (run/"evaluation"/c["pose_id"],)}
    write_json(run/"evaluation/solution-seal.json",solution)
    write_json(run/"evaluation/reuse.json",dict(baseline=str(prior),verified_old_seal_sha256=sha256(prior/"evaluation/solution-seal.json"),
        selected_step=step,baseline_p5d_reused=6,b_p5d_reused=0 if step else 6,b_new_backend_cases=6 if step else 0))
    aliases=prior/"score-aliases.json"
    old_score=read_json(prior/"evaluation/results.json")
    check_hash(aliases,old_score["alias_sha256"])
    # Re-run fixed scoring after the pose seal. It uses no optimizer and checks
    # the archived A against the same stated support graph and holdout cameras.
    score(dataset,run,aliases)
    result=read_json(run/"evaluation/results.json")
    assert result["denominator"]==6 and len(result["rows"])==24
    compare_a={(r["case"],r["phase"]):r for r in old_score["rows"] if r["arm"]=="A"}
    for r in result["rows"]:
        if r["arm"]=="A":
            old=compare_a[r["case"],r["phase"]]
            for key in ("mpjpe55_mm","pve_mm","pelvis_mm","cad_pairs","self_pairs","support"):
                if isinstance(old[key],float):
                    np.testing.assert_allclose(r[key],old[key],rtol=0,atol=1.e-6)
                elif r[key]!=old[key]:
                    raise ValueError(f"Frozen baseline score changed: {r['case']} {key}")
            assert old["status"]==r["status"]
    result_summary=gate(result["rows"],protocol)
    write_json(run/"summary.json",dict(**result_summary,selected_step=step,best_learned_step=selected["best_learned"]["step"],
        frozen_a_exact_scores=True,private_opened=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","prior","run"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    compare(args.dataset.resolve(),args.prior.resolve(),args.run.resolve())

