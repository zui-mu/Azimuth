"""Standalone reconstruction and sealed six-pose whole-body A/B assessment."""
import argparse
import csv
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from azimuth.body import BodyModel, load_pose, save_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import check_hash
from ..dataset.l5_contract import verify_camera_digest
from ..geometry.wholebody import compile_runtime, render_backgrounds, roster
from ..geometry.static_optics import camera_from_static_record, legacy_optics, validate_static_job
from ..model.wholebody import load_model, load_sample, save_prediction
from .evaluate import measurements
from .l5_physics import frozen_scene, refine_pose
from .l5_score import _score_surface
from .wholebody import body_packet, load_target, mapped_sites, mapping_for


def contact_hypotheses(scene,pose):
    """Use the prior geometric C admission and ranking, without learned contacts."""
    from interaction_generation.acceptance import CONTACT_GAP_M
    from interaction_generation.boundary_funnel import decode
    from interaction_generation.geometry import SURFACE_EPS_M

    body,atlas,cad,_=scene
    vertices,_=decode(body,*pose)
    tri=vertices[body.faces]
    area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals=np.zeros_like(vertices,dtype=float)
    for i in range(3):
        np.add.at(normals,body.faces[:,i],area)
    normals/=np.linalg.norm(normals,axis=-1,keepdims=True).clip(1.e-16)
    graph=[]
    for part in ("left_sole","right_sole","pelvis","left_palm","right_palm","back"):
        ids=atlas[part]
        points=vertices[ids]
        if not len(ids):
            continue
        required=max(min(3,len(ids)),int(np.ceil(.15*len(ids))))
        options=[]
        for surface in ("ground",*sorted(cad.regions)):
            if surface=="ground":
                n=np.broadcast_to([0.,0.,1.],points.shape)
                signed=points[:,2]
                distance=np.abs(signed)
            else:
                where=cad.nearest(points,surface)
                n=where.normal
                signed=np.einsum("ij,ij->i",points-where.closest_m,n)
                distance=where.distance_m
            hit=(distance<=.045)&(signed>=-.008)&(n[:,2]>=.7)&(np.einsum("ij,ij->i",normals[ids],n)<=-.25)
            if hit.sum()<required:
                continue
            exact=hit&(distance<=CONTACT_GAP_M)&(signed>=-SURFACE_EPS_M)
            key=(-int(exact.sum()),-int((hit&(distance<=.02)).sum()),float(np.median(distance[hit])),surface)
            options.append((key,dict(body_part=part,surface=surface,role="support",samples=ids.tolist())))
        if options:
            graph.append(min(options,key=lambda p:p[0])[1])
    return graph


def finish(scene, pose_path, output, graph, axes, *, refine):
    from interaction_generation.boundary_funnel import decode

    body,_,cad,verifier=scene
    output.mkdir(parents=True,exist_ok=False)
    initial=load_pose(pose_path)
    started=perf_counter()
    if refine:
        try:
            receipt,final=refine_pose(scene,initial,graph,axes)
        except (ValueError,RuntimeError,KeyError,np.linalg.LinAlgError) as error:
            receipt,final=dict(status="solver_exception",reason=str(error),accepted_steps=0),initial
    else:
        receipt,final=dict(status="not_requested",accepted_steps=0),initial
    verts,joints=decode(body,*final)
    save_pose(output/"pose.npz",*final)
    np.savez_compressed(output/"geometry.npz",vertices=verts,joints=joints,faces=body.faces,
                        q_native=final[0],t_native_m=final[1])
    proof=verifier.evaluate(*final,cad,graph)
    write_json(output/"runtime-physical.json",dict(contact_graph=graph,evaluation=proof,
        certification_scope="runtime inferred contact graph",solver=receipt,seconds=perf_counter()-started))


PHYSICS_POLICIES = ("off", "b1_v2", "b1_b2")


class InferencePolicyError(ValueError):
    """Invalid research policy combination."""


def _infer_policies(weights, refine, output_stage, pose_policy, physics_policy):
    import os
    from calibrated_pose.m1_runtime import resolve_policy

    try:
        pose = resolve_policy(pose_policy, contour=True)
    except ValueError as error:
        raise InferencePolicyError(str(error)) from error
    physics = physics_policy if physics_policy is not None else os.getenv("AZIMUTH_PHYSICS_POLICY") or "off"
    if physics not in PHYSICS_POLICIES:
        raise InferencePolicyError("Unknown physics policy. Choose off, b1_v2 or b1_b2.")
    if output_stage not in ("baseline", "full"):
        raise InferencePolicyError("Unknown output stage")
    if physics != "off" and output_stage != "baseline":
        raise InferencePolicyError(f"{physics} requires --output-stage baseline or select --physics-policy off.")
    if output_stage == "baseline":
        if refine:
            raise InferencePolicyError("--refine requires --output-stage full and --physics-policy off.")
        if weights is not None:
            raise InferencePolicyError("Use '-' in place of weights with --output-stage baseline.")
        if physics != "off" and pose != "m1":
            raise InferencePolicyError(f"--physics-policy {physics} requires --pose-policy m1.")
    elif weights is None:
        raise InferencePolicyError("--output-stage full requires a weights file.")
    return pose, physics


def _baseline_preflight(job, output):
    surfaces = job.get("surfaces")
    reason = None
    if not surfaces or not Path(surfaces).is_file():
        reason = "missing_surfaces"
    elif (sha256(Path(surfaces)) != job.get("surface_sha256")
          or not Path(job["cad"]).is_file() or sha256(Path(job["cad"])) != job.get("cad_sha256")):
        reason = "asset_contract_mismatch"
    if reason is not None:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output/"inference.json", dict(status="rejected_input", b1_applied=False,
                  b1_fallback_reason=reason, projection_applied=False))
        raise ValueError(f"Baseline input rejected: {reason}")


def infer(job, weights, output, refine, *, output_stage="full", pose_policy=None, physics_policy=None):
    started = perf_counter()
    pose_policy, physics_policy = _infer_policies(weights, refine, output_stage, pose_policy, physics_policy)
    static_views = None
    if output_stage == "baseline":
        _baseline_preflight(job, output)
        if not legacy_optics(job.get("cameras", ())):
            try:
                static_views = validate_static_job(job)
                verify_camera_digest(job,3,camera_reader=camera_from_static_record)
            except (KeyError, ValueError, TypeError) as error:
                output.mkdir(parents=True, exist_ok=False)
                write_json(output/"inference.json",dict(status="rejected_input", optics="static",
                    reason=str(error), b1_applied=False, b2_applied=False))
                raise InferencePolicyError(f"Invalid static optics: {error}") from error
    runtime=output/"runtime"
    empty_cache=None
    if "empty_rgb" not in job:
        empty_cache=output/"empty"
        render_backgrounds([job],empty_cache)
    prepared = perf_counter()
    if static_views is None:
        compile_runtime(job,runtime,cache=empty_cache,pose_policy=pose_policy)
    else:
        compile_runtime(job,runtime,pose_policy=pose_policy,static_views=static_views)
    compiled = perf_counter()
    sample,receipt=load_sample(runtime)
    if output_stage == "baseline":
        checked = perf_counter()
        details = None
        if physics_policy != "off":
            from calibrated_pose.b1_runtime import apply_runtime

            details = apply_runtime(runtime, output/"b1", sample, receipt)
        selected = output/"b1/pose.npz" if details is not None and details["b1_applied"] else runtime/"baseline.npz"
        b1_done = perf_counter()
        b2_fields = {}
        b2_timing = {}
        if physics_policy == "b1_b2":
            from calibrated_pose.b2_runtime import apply_runtime as apply_b2

            upper = apply_b2(runtime, output/"b1", output/"b2", receipt)
            selected = output/"b2/pose.npz"
            b2_fields = {key: upper[key] for key in ("b2_applied", "b2_fallback_reason")}
            b2_timing = {"b2_and_output": perf_counter()-b1_done}
        write_json(output/"inference.json", dict(status="ok", output_stage=output_stage,
            pose_policy_requested=pose_policy, selected_branch=receipt["contour"]["selected_branch"],
            physics_policy=physics_policy, b1_applied=bool(details and details["b1_applied"]),
            b1_fallback_reason=details["b1_fallback_reason"] if details else None,
            projection_applied=bool(details and details["projection_applied"]),
            projection_rejected_reason=details["projection_rejected_reason"] if details else None,
            runtime_sha256=sha256(runtime/"runtime.json"), uses_labels=False,
            pose_path=selected.relative_to(output).as_posix(), pose_sha256=sha256(selected),
            timings_s=dict(preflight_and_empty=prepared-started, compile_runtime=compiled-prepared,
                           verify_runtime=checked-compiled, b1_and_output=b1_done-checked, **b2_timing),
            **b2_fields, **({"optics_sha256":sha256(runtime/"optics.json")} if static_views else {})))
        return

    template=Path(job["template"])
    body=BodyModel(template)
    from ..geometry.wholebody_parts import compile_parts
    from ..model.wholebody_parts import SCHEMA as PART_SCHEMA, load_part_model

    state=torch.load(weights,map_location="cpu",weights_only=True)
    if state.get("schema")==PART_SCHEMA:
        net,step=load_part_model(state,body,receipt)
        parts,_=compile_parts(body,runtime,receipt,output/"parts")
        sample["part_contour"]=torch.from_numpy(parts)
    else:
        net,step=load_model(weights,body,receipt)
    save_prediction(net,body,sample,output/"first")
    scene=frozen_scene(dict(cad=Path(job["cad"]),surfaces=Path(job["surfaces"])),template)
    first=output/"first/pose.npz"
    graph=contact_hypotheses(scene,load_pose(first))
    finish(scene,first,output/"final",graph,np.asarray(job["cameras"][0]["R"])[:2],refine=refine)
    write_json(output/"inference.json",dict(step=step,weights_sha256=sha256(weights),
        runtime_sha256=sha256(runtime/"runtime.json"),uses_labels=False,
        pose_sha256=sha256(first),final_sha256=sha256(output/"final/pose.npz")))


def backend(dataset,run):
    cases,assets,shared=roster(dataset)
    batch=read_json(run/"batch.json")
    selected=read_json(run/"selection/selection.json")
    weights=run/"weights.pt"
    check_hash(weights,selected["weights_sha256"])
    check_hash(dataset/"dataset.json",batch["dataset_sha256"])
    protocol=read_json(run/"protocol.json")
    check_hash(run/"batch.json",protocol["runtime_batch_sha256"])
    for path,h in protocol["code"].items():
        repair = run/"backend-code-repair.json"
        if Path(path).resolve()==Path(__file__).resolve() and repair.is_file():
            note=read_json(repair)
            check_hash(run/"wholebody_eval.before-backend.py", h)
            if note["before"]!=h:
                raise ValueError("Backend repair does not match the training protocol")
            h=note["after"]
        check_hash(Path(path),h)
    cases=[c for c in cases if c["split"]=="validation"]
    body=BodyModel(shared["template"])
    finals={}
    scenes={}
    # Produce all first poses in one locked process, before any physical search.
    for c in cases:
        ident=c["pose_id"]
        folder=run/"evaluation"/ident
        sample,receipt=body_packet(run,batch,c)
        model,step=load_model(weights,body,receipt)
        assert step==selected["selected"]["step"]
        save_prediction(model,body,sample,folder/"B/first")
        (folder/"A/first").mkdir(parents=True)
        copyfile(run/"runtime"/ident/"baseline.npz",folder/"A/first/pose.npz")
        copyfile(run/"runtime"/ident/"baseline-mesh.npz",folder/"A/first/geometry.npz")
    write_json(run/"evaluation"/"first-seal.json",{
        c["pose_id"]:{f"{a}/{n}":sha256(run/"evaluation"/c["pose_id"]/a/"first"/n)
                      for a in ("A","B") for n in ("pose.npz","geometry.npz")} for c in cases})
    for c in cases:
        ident,key=c["pose_id"],c["furniture_id"]
        folder=run/"evaluation"/ident
        if key not in scenes:
            scenes[key]=frozen_scene(assets[key],shared["template"])
        receipt=read_json(run/"runtime"/ident/"runtime.json")
        graph=contact_hypotheses(scenes[key],load_pose(folder/"A/first/pose.npz"))
        axes=np.asarray(receipt["inputs"]["cameras"][0]["R"])[:2]
        write_json(folder/"shared-contact-graph.json",graph)
        for arm in ("A","B"):
            finish(scenes[key],folder/arm/"first/pose.npz",folder/arm/"final",graph,axes,refine=True)
            print(ident,arm,read_json(folder/arm/"final/runtime-physical.json")["solver"]["status"],flush=True)
        finals[ident]={str(path.relative_to(folder)):sha256(path) for path in sorted(folder.rglob("*")) if path.is_file()}
    write_json(run/"evaluation"/"solution-seal.json",finals)


def score_surface(c,asset,cad,meta,truth,verifier,aliases):
    result=_score_surface(c,asset,cad,meta["declared_graph"])
    missing={e["surface"] for e in meta["declared_graph"] if e["surface"]!="ground"}-result.regions.keys()
    if not missing:
        return result
    if aliases is None:
        raise ValueError(f"Missing sealed score-only CAD regions {missing}")
    fields=aliases[c["pose_id"]]
    if fields["certificate_sha256"]!=c["source_certificate_sha256"] or fields["cad_sha256"]!=cad.sha256:
        raise ValueError("Score-only region identity mismatch")
    regions=fields["regions"]
    if set(regions)!=missing or any(not ids or any(type(i)!=int or not 0<=i<len(cad.faces) for i in ids)
                                   for ids in regions.values()):
        raise ValueError("Invalid score-only region")
    surface=type(cad)(cad.vertices,cad.faces,{**result.regions,**regions})
    control=verifier.evaluate(truth["q"],truth["t"],surface,meta["declared_graph"])
    registered=read_json(Path(c["source_certificate"]))["certificate"]
    if control["status"]!="pass" or len(registered["contacts"])!=len(control["contacts"]):
        raise ValueError("Score-only face alias cannot reproduce the certified source")
    for old,new in zip(registered["contacts"],control["contacts"],strict=True):
        if old["close_count"]!=new["close_count"]:
            raise ValueError("Score-only face alias changed source contact counts")
        np.testing.assert_allclose(old["points_m"],new["points_m"],atol=1.e-8,rtol=0.)
    return surface


def score(dataset,run,alias_path):
    cases,assets,shared=roster(dataset)
    body=BodyModel(shared["template"])
    mapping=mapping_for(body)
    seals=read_json(run/"evaluation"/"solution-seal.json")
    aliases=read_json(alias_path) if alias_path else None
    rows=[]
    scenes={}
    for c in (c for c in cases if c["split"]=="validation"):
        ident,key=c["pose_id"],c["furniture_id"]
        folder=run/"evaluation"/ident
        try:
            for path,h in seals[ident].items():
                check_hash(folder/path,h)
            meta,truth=load_target(dataset,c,assets,shared)
            if key not in scenes:
                scenes[key]=frozen_scene(assets[key],shared["template"])
            _,_,cad,verifier=scenes[key]
            cad=score_surface(c,assets[key],cad,meta,truth,verifier,aliases)
            truth_skin,truth_dirs=mapped_sites(mapping,
                      torch.as_tensor(truth["vertices"][mapping.vertex_indices.numpy()],dtype=torch.float32),
                      torch.as_tensor(truth["joints"],dtype=torch.float32))
        except (KeyError,ValueError,RuntimeError,OSError) as error:
            rows.extend(dict(case=ident,arm=a,phase=p,status="score_inputs_failed",reason=str(error))
                        for a in ("A","B") for p in ("first","final"))
            continue
        for arm in ("A","B"):
            for phase in ("first","final"):
                path=folder/arm/phase
                try:
                    q,t=load_pose(path/"pose.npz")
                    with np.load(path/"geometry.npz",allow_pickle=False) as g:
                        v,j=g["vertices"],g["joints"]
                    metrics=measurements(j,v,truth,meta["frames"][4:])
                    rot=Rotation.from_rotvec(q[0]).inv()*Rotation.from_rotvec(truth["q"][0])
                    metrics["root_deg"]=float(np.degrees(rot.magnitude()))
                    skin,dirs=mapped_sites(mapping,torch.as_tensor(v[mapping.vertex_indices.numpy()],dtype=torch.float32),
                                                torch.as_tensor(j,dtype=torch.float32))
                    for n,part in enumerate(("left_palm","left_sole","right_palm","right_sole")):
                        width=3 if n%2==0 else 2
                        metrics[part+"_mm"]=float((skin[n,:width]-truth_skin[n,:width]).norm(dim=-1).mean()*1000)
                        metrics[part+"_deg"]=float(torch.rad2deg(torch.acos((dirs[n]*truth_dirs[n]).sum().clamp(-1,1))))
                    cert=verifier.evaluate(q,t,cad,meta["declared_graph"])
                    write_json(path/"frozen-certificate.json",cert)
                    solver=read_json(path/"runtime-physical.json")["solver"] if phase=="final" else {}
                    rows.append(dict(case=ident,arm=arm,phase=phase,**metrics,status=cert["status"],
                        cad_pairs=cert["cad"]["surface_pair_count"],cad_inside_body_vertices=cert["cad"]["inside_body_vertices"],
                        self_pairs=cert["self_intersection"]["new_pair_count"],ground_min_mm=cert["ground_min_mm"],
                        contact_pass=sum(v["status"]=="pass" for v in cert["contacts"]),contacts=len(cert["contacts"]),
                        support=cert["support"]["status"],support_reason=cert["support"]["reason"],
                        p5d_status=solver.get("status"),p5d_steps=solver.get("accepted_steps")))
                except (KeyError,ValueError,RuntimeError,OSError) as error:
                    rows.append(dict(case=ident,arm=arm,phase=phase,status="score_failed",reason=str(error)))
    with (run/"paired.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
        writer.writeheader()
        writer.writerows(rows)
    write_json(run/"evaluation"/"results.json",dict(denominator=6,rows=rows,
        alias_sha256=sha256(alias_path) if alias_path else None,
        first_seal_sha256=sha256(run/"evaluation"/"first-seal.json"),
        solution_seal_sha256=sha256(run/"evaluation"/"solution-seal.json")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("backend","score"):
        p=sub.add_parser(name)
        p.add_argument("dataset",type=Path)
        p.add_argument("run",type=Path)
        if name=="score":
            p.add_argument("--aliases",type=Path)
    p=sub.add_parser("infer")
    p.add_argument("job",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--refine",action="store_true")
    p.add_argument("--output-stage", choices=("baseline", "full"), default="full")
    p.add_argument("--pose-policy", choices=("raw_a", "m1"))
    p.add_argument("--physics-policy", choices=PHYSICS_POLICIES)
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.command=="infer":
        try:
            infer(read_json(args.job), None if args.weights == Path("-") else args.weights,
                  args.output.resolve(), args.refine, output_stage=args.output_stage,
                  pose_policy=args.pose_policy, physics_policy=args.physics_policy)
        except InferencePolicyError as error:
            parser.error(str(error))
    elif args.command=="backend":
        backend(args.dataset.resolve(),args.run.resolve())
    else:
        score(args.dataset.resolve(),args.run.resolve(),args.aliases)


if __name__=="__main__":
    main()

