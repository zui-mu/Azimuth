"""Score L5 poses with the unchanged exact verifier and shared optional P5D search."""

from pathlib import Path

import numpy as np
import torch

from azimuth.body import load_pose
from ..assets.roundtrip import read_json
from ..dataset.l5_contract import surface_regions


def frozen_scene(asset, template):
    from interaction_generation.geometry import OriginalMesh
    from interaction_generation.p5c_batch_yield import OPTIONS, load_body
    from interaction_generation.acceptance import StaticVerifier

    vertices, faces, regions=surface_regions(asset["cad"],asset["surfaces"])
    flipped=read_json(asset["surfaces"]).get("oriented_flipped_indices",[])
    faces[np.asarray(flipped,dtype=int)]=faces[np.asarray(flipped,dtype=int),::-1]
    cad=OriginalMesh(vertices,faces,regions)
    if not cad.closed or cad.sha256!=read_json(asset["surfaces"])["mesh_sha256"]:
        raise ValueError("L5 physical evaluation requires the original closed CAD topology and winding")
    # The frozen toe calibration hashes the decoded rest buffers. The
    # historical CPU verifier built and evaluated those buffers with one thread.
    torch.set_num_threads(1)
    body,atlas=load_body(template,"neutral")
    verifier=StaticVerifier(body,**OPTIONS)
    if not verifier.toe_classifier.calibrated:
        raise ValueError("Frozen toe calibration does not match the registered neutral CPU verifier")
    return body,atlas,cad,verifier


def shared_contacts(body, atlas, cad, q, t):
    from interaction_generation.acceptance import contact_measurement
    from interaction_generation.boundary_funnel import decode

    vertices,_=decode(body,q,t)
    choices={f"{side}_sole":["ground","bench_top"] for side in ("left","right")}
    choices["pelvis"]=["seat","bench_top"]
    choices.update({f"{side}_palm":["table_top",f"{side}_armrest"] for side in ("left","right")})
    selected=[]
    for part,surfaces in choices.items():
        candidates=[]
        for surface in surfaces:
            if surface!="ground" and surface not in cad.regions:
                continue
            edge=dict(body_part=part,surface=surface,samples=atlas[part].tolist(),
                      role="touch" if part.endswith("_palm") else "support")
            result=contact_measurement(vertices,cad,edge)
            if result["status"]=="pass":
                candidates.append((result["close_count"], result["p50_distance_mm"], edge))
        if candidates:
            selected.append(min(candidates,key=lambda x:(-x[0],x[1],x[2]["surface"]))[2])
    return selected


def evaluate_pose(verifier, cad, pose, declared):
    q,t=load_pose(pose)
    return verifier.evaluate(q,t,cad,declared)


def refine_pose(scene, starting, contacts, axes):
    from interaction_generation.solver import JointRefinement, SolverConfig, solve

    body,_,cad,verifier=scene
    if not any(edge["role"]=="support" for edge in contacts):
        return dict(status="unsupported_contact_evidence",accepted_steps=0), starting
    result=solve(body,verifier,cad,[],{},axes,starting_pose=starting,known_contacts=contacts,
                 config=SolverConfig(max_starts=1,max_iterations=8, max_solutions=1),
                 joint_refinement=JointRefinement(seconds=30.))
    candidate=result["solutions"][0] if result["solutions"] else result["diagnostic"]
    accepted=result["joint_search"]["accepted_steps"]
    receipt=dict(status="accepted" if result["solutions"] and accepted else
                 ("already_accepted" if result["solutions"] else
                  ("timed_out" if result["joint_search"].get("timed_out") else "rejected_keep_start")),
                 starts=result["starts_used"], accepted_steps=accepted, timing=result["timing"],
                 diagnostic_certificate=candidate.report if candidate else None)
    final=(candidate.q,candidate.t) if result["solutions"] else starting
    return receipt,final
