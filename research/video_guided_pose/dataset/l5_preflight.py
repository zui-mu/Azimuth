"""Run the L5 two-development-furniture experiment with zero optimization."""

from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np

from azimuth.body import BodyModel, load_pose
from ..asset_contract import sha256
from ..assets.posed import export_bound_pose
from ..assets.roundtrip import read_json, write_json
from ..model.features import encode_features
from ..model.l5 import make_initial_checkpoint
from ..training.evaluate import measurements
from ..training.fit import prepare_target
from ..training.l5 import protocol_core, validate_protocol
from ..training.l5_physics import evaluate_pose, frozen_scene, shared_contacts
from ..observations.keypoints import JOINT_IDS
from .contracts import load_supervision
from .l5 import copy_binding, make_data
from .l5_contract import load_runtime


def exact_pose(first,second):
    return all(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
               for a,b in zip(load_pose(first),load_pose(second),strict=True))


def predict_child(rt,asset,shared,checkpoint,out,inventory,case,flag):
    folder=inventory / f"{case}-{flag}"
    folder.mkdir()
    inputs=folder/"runtime"
    inputs.mkdir()
    for name in ("observations.json","observations.npz","triangulation.json"):
        shutil.copyfile(rt/name,inputs/name)
    shutil.copyfile(rt/"g1/coarse_pose.npz",inputs/"coarse_pose.npz")
    if flag=="bad_camera":
        obs=read_json(inputs/"observations.json")
        obs["cameras"][0]["t"][0]+=.02
        write_json(inputs/"observations.json",obs)
    cfg=folder/"assets.json"
    write_json(cfg,{k:str(value) for k,value in dict(cad=asset["cad"],template=shared["template"],
                                                    surfaces=asset["surfaces"]).items()})
    command=[sys.executable,"-B","-m","video_guided_pose.model","predict-l5","--observations",
             str(inputs/"observations.json"),"--initial-pose",str(inputs/"coarse_pose.npz"),
             "--assets",str(cfg),"--checkpoint",str(checkpoint),"--output",str(out)]
    begin=perf_counter()
    with (folder/"predict.log").open("w",encoding="utf-8") as stream:
        r=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,cwd=folder,check=False,timeout=120)
    error=(folder/"predict.log").read_text(encoding="utf-8-sig")
    write_json(folder/"launch.json",dict(command=command,exit_code=r.returncode,seconds=perf_counter()-begin))
    if flag=="legitimate" and r.returncode:
        raise RuntimeError(error)
    if flag=="bad_cad" and (not r.returncode or "Hash mismatch" not in error or out.exists()):
        raise ValueError("L5 failed to reject the wrong per-pose CAD")
    if flag=="bad_camera" and (not r.returncode or "camera and CAD binding" not in error or out.exists()):
        raise ValueError("L5 failed to reject the wrong per-pose camera")


def run_preflight(protocol,fixtures,output):
    from interaction_generation import acceptance,p4_joint_search

    started=perf_counter()
    specification=read_json(protocol)
    validate_protocol(specification)
    if (sha256(Path(acceptance.__file__))!=specification["frozen_verifier_sha256"]
            or sha256(Path(p4_joint_search.__file__))!=specification["frozen_solver_sha256"]):
        raise ValueError("Frozen L5 preflight sources differ from the protocol pin")
    inv=read_json(fixtures)
    if {r["furniture_id"] for r in inv["cases"]}!={"table_variant","chair_side_panel_arm_dev"} or len(inv["cases"])!=2:
        raise ValueError("L5 preflight uses the two locked development fixtures only")
    output.mkdir(parents=True,exist_ok=False)
    assets,shared,cases=make_data(fixtures,output/"cases",mode="development",preflight=True)
    body=BodyModel(shared["template"])
    ckpt=output/"l5-init.pt"
    make_initial_checkpoint(body,shared["template"],[assets["table_variant"]["cad_sha256"]],ckpt)
    isolated=output/"isolated"
    isolated.mkdir()
    summaries=[]
    for case in cases:
        ident,furniture=case["pose_id"],case["furniture_id"]
        folder=output/"cases"/ident
        rt=folder/"runtime"
        init=rt/"g1/coarse_pose.npz"
        asset=assets[furniture]
        if case["fit_status"]!="fit":
            summaries.append(dict(case,preflight="g1_failed"))
            continue
        out=folder/"prediction"
        predict_child(rt,asset,shared,ckpt,out,isolated,ident,"legitimate")
        predict_child(rt,asset,shared,ckpt,folder/"invalid-camera",isolated,ident,"bad_camera")
        other=assets["table_variant" if furniture!="table_variant" else "chair_side_panel_arm_dev"]
        predict_child(rt,other,shared,ckpt,folder/"invalid-cad",isolated,ident,"bad_cad")
        if not exact_pose(init,out/"pose.npz"):
            raise ValueError("L5 zero initialization changed native parameters")
        with np.load(rt/"g1/coarse_geometry.npz",allow_pickle=False) as g1,np.load(out/"geometry.npz",allow_pickle=False) as result:
            if any(not np.array_equal(g1[k],result[k]) for k in ("q_native","t_native_m","faces")):
                raise ValueError("L5 zero initialization changed pose or topology")
            if any(np.max(np.abs(g1[k]-result[k]))>1.e-6 for k in ("vertices","joints")):
                raise ValueError("L5 zero initialization deviated from G1 positions")
            label_meta,label=load_supervision(folder/"scoring/supervision.json",ident,case["split"])
            score=measurements(result["joints"],result["vertices"],label,label_meta["frames"][4:])
        obs,packet,tri=load_runtime(rt/"observations.json",init,asset["cad"],asset["surfaces"],shared["template"])
        sample=encode_features(body,obs,packet,tri,init,asset["cad"])
        mask=prepare_target(obs["cameras"],label,sample)
        support=mask["visible"].sum(dim=0).tolist()
        orientation={str(j):support[JOINT_IDS.index(j)] for j in (1,2,16,17)}
        scene=frozen_scene(asset,shared["template"])
        physics=evaluate_pose(scene[-1],scene[-2],out/"pose.npz",label_meta["declared_graph"])
        write_json(folder/"zero_step_certificate.json",physics)
        write_json(folder/"shared_runtime_contacts.json",dict(
            roles=shared_contacts(*scene[:3],*load_pose(init)),source="G1 only, original CAD and frozen patch checker"))
        binding=copy_binding(shared["binding"],asset["cad"],folder/"binding")
        editable=folder/"editable"
        editable.mkdir()
        _,reopen,match=export_bound_pose(binding,asset["cad"],shared["template"],shared["blender"],
                                        out/"pose.npz",out/"geometry.npz",editable,
                                        identity=f"L5_preflight_{ident}",comparison="zero L5 checkpoint prediction")
        write_json(editable/"readback.json",dict(status=reopen["status"],mesh=match,detail=reopen))
        summaries.append(dict(case,preflight="pass",zero_native_exact=True,
                              swapped_cad_rejected=True,altered_camera_rejected=True,
                              pose_scores=score,physical_status=physics["status"],
                              direct_root_orientation=dict(support=orientation,active=mask["root_rotation_ok"],
                                                           reason="sufficient" if mask["root_rotation_ok"]
                                                           else "fewer_than_three_torso_joints_with_two_views"),
                              new_cad_checkpoint_accepted=not read_json(out/"prediction.json")["training_cad_seen"],
                              editable=match))
    successful=sum(c["preflight"]=="pass" for c in summaries)
    write_json(output/"preflight.json",dict(status="pass" if successful==2 else "fail",
        successful_cases=successful,cases=summaries,checked_poses=2,
        root_rotation_direct_cases=sum(c.get("direct_root_orientation",{}).get("active",False) for c in summaries),
        checkpoint_step=0, optimizer_updates=0, checkpoint_sha256=sha256(ckpt),protocol_sha256=sha256(protocol),
        protocol_core_sha256=protocol_core(specification),seconds=perf_counter()-started))
    return successful==2
