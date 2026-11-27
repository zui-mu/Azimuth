"""Lock and replay Node B using immutable weak sketches and original CAD."""
import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from .acceptance import StaticVerifier, support_equilibrium
from .body import ShapeBodyModel, load_shape_pose, save_shape_pose
from .geometry import OriginalMesh
from .pose_priors import shoulder_metrics
from .sketch import load_sketch
from .solver import SolverConfig, solve


SHAPES = {"neutral": (0.,)*10, "shaped": (1.5,-1.,.5)+(0.,)*7}
SIDE_VIEW = ((0,1,0),(0,0,-1))
MAX_STARTS = 8
MAX_ITERS = 28


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path,value):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def _sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def _inside(root,name):
    path = (root/name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or out-of-directory input {name}.")
    return path


def read_triangular_obj(path):
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        cells = line.partition("#")[0].split()
        if not cells:
            continue
        if cells[0] == "v" and len(cells)==4:
            vertices.append([float(value) for value in cells[1:]])
        if cells[0] == "f":
            indices = [int(value.split("/")[0]) for value in cells[1:]]
            if len(indices)!=3 or min(indices)<1:
                raise ValueError("Use original triangular OBJ faces with positive indices.")
            faces.append([i-1 for i in indices])
    return np.array(vertices),np.array(faces)


def _rows(root):
    manifest = _read(root/"fixtures.json")
    return manifest["rows"] if isinstance(manifest,dict) else manifest


def _model_receipt(model,base):
    manifest = _read(base/"inputs.json")
    if _sha(model)!=manifest["model_sha256"]:
        raise ValueError("Model mismatch against Node A licensed template receipt.")
    return manifest


def lock_inputs(root,base,model):
    manifest = _model_receipt(model,base)
    cases = _rows(root)
    corpus = {"fixtures.json":_sha(root/"fixtures.json")}
    if len({case["id"] for case in cases})!=len(cases):
        raise ValueError("Duplicate fixture IDs.")
    for case in cases:
        original = _inside(root,case["asset"])
        sha = _sha(original)
        if case["sha256"]!=sha:
            raise ValueError(f"Original CAD mismatch for {case['id']}")
        observation = _inside(root,case["sketch"])
        sketch = load_sketch(observation)
        if sketch["record_kind"]!="image_observation" or len(sketch["views"])!=1:
            raise ValueError("Each weak sketch must contain a single image level observation.")
        cad = OriginalMesh(*read_triangular_obj(original),case["regions"])
        if not cad.closed:
            raise ValueError(f"Fixture CAD is not closed: {case['asset']}")
        if case["group"]=="base" and sha!=manifest["cad"][case["family"]]["file_sha256"]:
            raise ValueError(f"Base CAD differs from Node A: {case['asset']}")
        corpus[case["asset"]] = sha
        corpus[case["sketch"]] = _sha(observation)
    prior = {"inputs.json":_sha(base/"inputs.json"),"results.json":_sha(base/"results.json")}
    for case in manifest["fixtures"]:
        if case["fixture"] == "positive":
            prior[case["pose"]] = _sha(_inside(base,case["pose"]))
    return dict(receipt_version=1, frozen_files=corpus, node_a_inputs=prior,
                smplx_sha256=_sha(model), budget=asdict(SolverConfig(MAX_STARTS,MAX_ITERS,1)),
                case_count=len(cases), training_runs=0, node_a_cad_match=True)


def _same_input_files(lock,root,base,model):
    for file,sha in lock["frozen_files"].items():
        if _sha(_inside(root,file))!=sha:
            raise ValueError(f"Changed frozen fixture input: {file}")
    for file,sha in lock["node_a_inputs"].items():
        if _sha(_inside(base,file))!=sha:
            raise ValueError(f"Changed read-only Node A input: {file}")
    if _sha(model)!=lock["smplx_sha256"]:
        raise ValueError("Changed frozen SMPL-X asset.")


def _protect_paths(*roots):
    """Refuse writes to historical evidence and to the current frozen fixture bank."""
    protected = tuple(path.resolve() for path in roots)
    def reject(path):
        if isinstance(path,(str,bytes,os.PathLike)):
            path = Path(os.fsdecode(path)).resolve()
            if any(path.is_relative_to(root) for root in protected):
                raise PermissionError(f"Read-only evidence path: {path}")
    def audit(event,args):
        if event == "open":
            path,mode,flags = args
            if (isinstance(mode,str) and any(c in mode for c in "wax+")) or (
                isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
                reject(path)
        elif event in {"os.mkdir","os.remove","os.rmdir","os.chmod","os.unlink"}:
            reject(args[0])
        elif event in {"os.rename","os.replace"}:
            reject(args[0])
            reject(args[1])
    sys.addaudithook(audit)


def _angle(a,b):
    a,b = a/np.linalg.norm(a),b/np.linalg.norm(b)
    return float(np.rad2deg(np.arccos(np.clip(a@b,-1,1))))


def features_for_pose(body,q,t,report,criteria=None):
    criteria = criteria or {}
    with torch.inference_mode():
        _,joints = body(torch.from_numpy(q),torch.from_numpy(t),mesh=False)
    j = joints.numpy()
    shoulder_center = (j[16]+j[17])*.5
    torso = shoulder_center-j[0]
    lean = float(np.rad2deg(np.arctan2(torso[1],torso[2])))
    arm = [_angle(j[18+i]-j[16+i], np.array([0.,0.,-1.])) for i in range(2)]
    flex = [_angle(j[18+i]-j[16+i], j[20+i]-j[18+i]) for i in range(2)]
    table = [c for c in report["contacts"] if c["body_part"].endswith("_palm")]
    palms = {c["body_part"]:np.mean(c["points_m"],axis=0).tolist() for c in table if c["points_m"]}
    floor = [c for c in report["contacts"] if c["body_part"].endswith("_sole")]
    soles = {c["body_part"]:np.mean(c["points_m"],axis=0).tolist() for c in floor if c["points_m"]}
    result = dict(torso_forward_lean_deg=lean, elbow_flex_difference_deg=abs(flex[0]-flex[1]),
                  upper_arm_from_down_deg=arm,palm_centers_m=palms,sole_centers_m=soles,
                  root_furniture_m=j[0].tolist(),failed=[])
    result.update(shoulder_metrics(j[None])[0])
    if lean<criteria.get("min_torso_lean_deg",-180):
        result["failed"].append("insufficient_torso_forward_lean")
    if result["elbow_flex_difference_deg"]<criteria.get("min_elbow_flex_difference_deg",0):
        result["failed"].append("insufficient_elbow_asymmetry")
    if "min_palm_load_each" in criteria:
        supported = [c for c in report["contacts"] if c["role"]=="support" and c["status"]=="pass"]
        groups = [f"{i}:{row['body_part']}" for i,row in enumerate(supported)]
        requirements = {name:criteria["min_palm_load_each"] for name in groups if name.endswith("_palm")}
        if len(requirements)!=2:
            result["failed"].append("bilateral_palm_support_missing")
        else:
            loads = support_equilibrium(
                np.array(report["support"]["estimated_com_m"]),
                [p for row in supported for p in row["points_m"]],
                [n for row in supported for n in row["normals"]],
                groups=[g for g,row in zip(groups,supported,strict=True) for _ in row["points_m"]],
                minimum_loads=requirements)
            result["required_palm_load_model"] = loads
            if loads["status"]!="pass":
                result["failed"].append("bilateral_load_infeasible_in_static_model")
    return not result["failed"],result


def _payload(body,result,directory,ident):
    poses = []
    for i,s in enumerate(result["solutions"]):
        pose = f"{ident}__solution_{i+1}.npz"
        save_shape_pose(directory/pose,s.q,s.t,body.betas.numpy())
        feature = s.features or features_for_pose(body,s.q,s.t,s.report)[1]
        poses.append(dict(pose=pose,sha256=_sha(directory/pose),start=s.start,
                          cost=(s.cost if np.isfinite(s.cost) else None),features=feature,
                          independent=s.report))
    diagnostic = result["diagnostic"]
    value = dict(status=result["status"],solutions=poses,starts_used=result["starts_used"],
                 logs=result["logs"],excluded=result["excluded"],timing=result["timing"])
    if diagnostic is not None:
        pose = f"{ident}__best_rejected.npz"
        save_shape_pose(directory/pose,diagnostic.q,diagnostic.t,body.betas.numpy())
        value["diagnostic_pose"] = pose
        value["diagnostic_independent"] = diagnostic.report
        value["diagnostic_features"] = diagnostic.features or features_for_pose(
            body,diagnostic.q,diagnostic.t,diagnostic.report)[1]
    return value


def run(root,base,model,lockpath,directory,*,group,joint_folds=False,case_ids=None,fast_acceptance=False,
        intrinsic_toes=False):
    lock = _read(lockpath)
    _same_input_files(lock,root,base,model)
    directory.mkdir(parents=True,exist_ok=False)
    manifest = _model_receipt(model,base)
    source = Path(__file__).resolve().parent
    source_lock = {s.name:_sha(s) for s in sorted(source.glob("*.py"))}
    _write(directory/"execution.json",dict(
        frozen_receipt_sha256=_sha(lockpath),smplx_sha256=lock["smplx_sha256"],
        source=source_lock,python=sys.version,
        python_executable=sys.executable,phase=group,training_runs=0,joint_folds=joint_folds,
        case_selection=case_ids,fast_acceptance=fast_acceptance,intrinsic_toes=intrinsic_toes))
    body_seconds = perf_counter()
    models = {name:ShapeBodyModel(model,beta) for name,beta in SHAPES.items()}
    verifiers = {name:StaticVerifier(body) for name,body in models.items()}
    study_verifiers = ({
        name:StaticVerifier(body,allow_joint_folds=joint_folds,allow_intrinsic_toes=intrinsic_toes)
        for name,body in models.items()} if joint_folds or intrinsic_toes else verifiers)
    baseline_init = perf_counter()-body_seconds
    rows, comparisons, regressions = [], [], []
    cad_cache = {}
    if group in ("all","regression"):
        for row in manifest["fixtures"]:
            if row["fixture"]!="positive":
                continue
            shape = "shaped" if any(row["betas"]) else "neutral"
            body, verifier = models[shape],verifiers[shape]
            asset = manifest["cad"][row["family"]]
            key = asset["file"]
            if key not in cad_cache:
                cad_cache[key] = OriginalMesh(*read_triangular_obj(base/key),asset["regions"])
            cad = cad_cache[key]
            q,t,_ = load_shape_pose(base/row["pose"])
            for name,pose in (
                ("certified",(q,t)),
                ("perturbed",(q,t+np.array([.008,.012,-.004],np.float32))),
            ):
                ident = f"regression_{row['id']}_{name}"
                start_initial = perf_counter()
                initial = verifier.evaluate(*pose,cad,row["contacts"])
                initial_check_s = perf_counter()-start_initial
                result = solve(body,verifier,cad,None,{},SIDE_VIEW,
                               config=SolverConfig(1 if name=="certified" else 3,MAX_ITERS,1),
                               starting_pose=pose,known_contacts=row["contacts"],certified_initial=initial)
                print(ident,result["status"],result["timing"]["rollbacks"],flush=True)
                regressions.append(dict(id=ident,source_id=row["id"],family=row["family"],group="regression",
                    shape=shape,asset=key,mode=name,initial_status=initial["status"],
                    initial_checks=initial["checks"],baseline_check_s=initial_check_s,
                    **_payload(body,result,directory,ident)))
                _write(directory/f"{ident}.json",regressions[-1])
    if group in ("all","weak","base","variant","multi"):
        for case in _rows(root):
            if group in ("base","variant") and case["group"]!=group:
                continue
            if group=="multi" and (case["family"]!="bench" or case["group"]!="base"):
                continue
            if case_ids and case["id"] not in case_ids:
                continue
            shape, ident = case["shape"],case["id"]
            asset = case["asset"]
            if asset not in cad_cache:
                cad_cache[asset] = OriginalMesh(*read_triangular_obj(root/asset),case["regions"])
            cad = cad_cache[asset]
            body,verifier = models[shape],study_verifiers[shape]
            sketch = load_sketch(root/case["sketch"])
            wanted = 2 if group=="multi" or case.get("multi_solution",False) else 1
            config = SolverConfig(MAX_STARTS,MAX_ITERS,wanted,fast_acceptance=fast_acceptance)
            kwargs = dict(config=config,extra_accept=lambda q,t,r:features_for_pose(body,q,t,r,case.get("criteria")))
            result = solve(body,verifier,cad,sketch,case["semantic_regions"],case["view_axes"],**kwargs)
            data = dict(id=ident,family=case["family"],group=case["group"],shape=shape,asset=asset,
                        sketch=case["sketch"],criteria=case.get("criteria",{}),required_solutions=wanted,
                        **_payload(body,result,directory,ident))
            rows.append(data)
            _write(directory/f"{ident}.json",data)
            print(ident,result["status"],len(result["solutions"]),result["starts_used"],flush=True)
            if result["solutions"] and not comparisons:
                renamed = {**sketch,"interaction_id":"alternative_action_label"}
                renamed["hypotheses"] = [{**h,"id":f"alternative_{i}"} for i,h in enumerate(sketch["hypotheses"])]
                renamed_case = {**case,"id":"different_furniture_id","asset":"different_furniture.obj"}
                alias = OriginalMesh(cad.vertices,cad.faces,renamed_case["regions"])
                replay = solve(body,verifier,alias,renamed,renamed_case["semantic_regions"],
                               renamed_case["view_axes"],**kwargs)
                comparison = (result["status"]==replay["status"] and result["starts_used"]==replay["starts_used"] and
                              len(replay["solutions"])==len(result["solutions"]) and
                              all(np.array_equal(x.q,y.q) and np.array_equal(x.t,y.t)
                                  for x,y in zip(result["solutions"],replay["solutions"],strict=True)))
                comparisons.append(dict(case=ident,renamed_action=renamed["interaction_id"],
                                        renamed_asset=renamed_case["asset"],bitwise_equal=comparison,
                                        compared_solutions=len(result["solutions"]),same_cad_geometry_sha256=alias.sha256))
    _same_input_files(lock,root,base,model)
    if any(_sha(source/name)!=sha for name,sha in source_lock.items()):
        raise ValueError("Source changed while this replay was running.")
    records = rows+regressions
    timing = {k:median(row["timing"][k] for row in records) for k in records[0]["timing"]} if records else {}
    _write(directory/"results.json",dict(rows=rows,regressions=regressions,rename_equivalence=comparisons,
        setup_s=baseline_init,median_per_case=timing,frozen_inputs_verified_after=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["lock","run"])
    parser.add_argument("--fixtures",type=Path,required=True)
    parser.add_argument("--node-a",type=Path,required=True)
    parser.add_argument("--smplx",type=Path,required=True)
    parser.add_argument("--lock",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--group",choices=["all","regression","weak","base","variant","multi"],default="all")
    parser.add_argument("--algorithm",type=Path,help="Optional preregistered source manifest for formal replay")
    parser.add_argument("--joint-folds",action="store_true",help="Enable recorded shallow-body-fold policy for weak trials")
    parser.add_argument("--fast-acceptance",action="store_true",help="Defer exact self-intersection for irrevocably rejected starts")
    parser.add_argument("--intrinsic-toes",action="store_true",help="Enable calibrated template-specific toe adjudication")
    parser.add_argument("--read-only-root",type=Path,action="append",default=[])
    parser.add_argument("--case",action="append",help="Development case selection only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    _protect_paths(args.node_a.resolve().parents[1],args.fixtures,*args.read_only_root)
    if args.mode=="lock":
        _write(args.lock,lock_inputs(args.fixtures,args.node_a,args.smplx))
    else:
        if args.output is None:
            parser.error("--output is required for run")
        if args.algorithm is not None:
            manifest = _read(args.algorithm)
            location = Path(__file__).resolve().parent
            if _sha(args.lock)!=manifest["fixture_lock_sha256"] or any(
                    _sha(_inside(location,name))!=sha for name,sha in manifest["source_sha256"].items()):
                raise ValueError("Formal algorithm or fixture hashes differ from preregistration.")
            policies = manifest.get("allowed_self_policies",[[manifest.get("joint_folds",False),
                                                               manifest.get("intrinsic_toes",False)]])
            if (args.case or [args.joint_folds,args.intrinsic_toes] not in policies or
                    manifest.get("fast_acceptance",False)!=args.fast_acceptance):
                raise ValueError("Formal ablation and fold-policy options differ from preregistration.")
        run(args.fixtures,args.node_a,args.smplx,args.lock,args.output,group=args.group,
            joint_folds=args.joint_folds,case_ids=args.case,fast_acceptance=args.fast_acceptance,
            intrinsic_toes=args.intrinsic_toes)


if __name__=="__main__":
    main()
