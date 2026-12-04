"""Prepare calibrated per-furniture data without opening the blind score package."""

from pathlib import Path
import re
import shutil

import cv2
import numpy as np
import torch

from azimuth.body import BodyModel, load_pose
from azimuth.geometry import look_at
from ..asset_contract import asset_identity, sha256, validate_manifest
from ..assets.roundtrip import forward, read_json, write_json
from ..camera.media import render_worker
from ..camera.track import FOCAL, HEIGHT, WIDTH
from ..geometry.coarse import fit_arm, verify_pose
from ..observations.keypoints import CONFIDENCE_MIN, detect_observations, load_detector, save_observations
from .contracts import check_hash
from .l5_contract import (CAD_QUOTAS, RUNTIME_SCHEMA, check_partition, digest, hex_sha, load_runtime,
                          lock_cameras, surface_regions, validate_camera_lock)
from .prepare import private_visibility


def resolve(parent, value):
    return (parent / value).resolve()


def get_catalogue(path, *, scope="development"):
    doc = read_json(path)
    if doc["schema"] != "azimuth-l5-catalogue/1" or set(doc["assets"]) != set(CAD_QUOTAS):
        raise ValueError("Expected the locked four-CAD local catalogue")
    shared = {key: resolve(path.parent, value) for key,value in doc["shared"].items() if not key.endswith("sha256")}
    check_hash(shared["template"], doc["shared"]["template_sha256"])
    if scope not in ("development","independent"):
        raise ValueError("Unknown four-CAD asset access scope")
    for ident, row in doc["assets"].items():
        if row["use"] != ("local_independent_only" if ident == "l5_sofa_holdout" else "local_development"):
            raise ValueError(f"CAD use and partition mismatch for {ident}")
        if (ident=="l5_sofa_holdout") != (scope=="independent"):
            row.pop("cad")
            row.pop("surfaces")
            continue
        for key in ("cad", "surfaces"):
            row[key] = resolve(path.parent, row[key])
        check_hash(row["cad"], row["cad_sha256"])
        check_hash(row["surfaces"], row["surface_sha256"])
        surface_regions(row["cad"], row["surfaces"])
    if any(len({item[field] for item in doc["assets"].values()}) != 4
           for field in ("cad_sha256", "cad_lineage", "cad_family")):
        raise ValueError("L5 requires four distinct CADs, lineages and families")
    return doc["assets"], shared


def camera_rows(furniture, vertices):
    """Six prelisted directions with targets based on furniture extents only."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center = (low+high)*.5
    aim = np.array([center[0], center[1]+.06, .83])
    radius = max(3.5, 2.4*(high-low).max())
    directions = ((.75, .88, 1.20), (-.94, .50, 1.42), (-.84,-.74,1.24),
                  (.81,-.82,1.60), (.03,.99,1.79), (.99,-.12,1.20))
    result = []
    for i,(x,y,z) in enumerate(directions, 1):
        xy = np.array([x,y])
        eye = np.r_[aim[:2]+radius*xy/np.linalg.norm(xy), z]
        frame = look_at(f"{furniture}_{i:02d}",eye,aim,WIDTH,HEIGHT,FOCAL)
        result.append(dict(id=frame.id, width=WIDTH, height=HEIGHT, K=frame.K.tolist(),
                           R=frame.R.tolist(), t=frame.t.tolist(), pixel_from_source=np.eye(3).tolist()))
    return result


def encode_packet(source):
    uv = np.zeros((4,133,2))
    conf = np.zeros((4,133))
    valid = np.zeros((4,133),dtype=bool)
    for i,row in enumerate(source):
        if row["body_detected"]:
            uv[i] = row["uv133_px"]
            conf[i] = np.clip(row["scores133"],0,1)
            valid[i] = ((uv[i]>=0).all(axis=1) & (uv[i]<[WIDTH,HEIGHT]).all(axis=1) &
                        (conf[i]>=CONFIDENCE_MIN))
    return dict(uv_px=uv, confidence=conf, valid=valid)


def verify_pose_certificate(source, asset, shared, *, preflight=False):
    path, proof = Path(source["pose"]), Path(source["certificate"])
    cert = read_json(proof)
    for file, expected in ((path,source["pose_fingerprint"]), (path,cert["pose_sha256"]),
                           (asset["cad"], cert["cad_sha256"]), (shared["template"], cert["template_sha256"])):
        check_hash(file, expected)
    if (cert["status"] != "pass" or cert["certificate"]["status"] != "pass") and not (
            preflight and source.get("preflight_only") and source["seen"]):
        raise ValueError(f"Missing exact positive source certificate for {source['pose_id']}")
    return path, proof, cert


def prepare_case(source, asset, shared, body, detector, weights, folder, *, independent=False, preflight=False):
    expected = source["split"] == "independent"
    if expected != independent or asset["use"] != ("local_independent_only" if expected else "local_development"):
        raise ValueError("L5 render process does not own this sample split")
    pose_path, proof, certificate = verify_pose_certificate(source, asset, shared, preflight=preflight)
    folder.mkdir(parents=True, exist_ok=False)
    cv, cf, _ = surface_regions(asset["cad"], asset["surfaces"])
    cameras = camera_rows(source["furniture_id"],cv)
    q,t = load_pose(pose_path)
    mesh = forward(body,q,t,np.eye(4))
    score, rgb, runtime = (folder/name for name in ("scoring","rgb","runtime"))
    for path in (score,rgb,runtime):
        path.mkdir()
    cad_file, body_file = folder/"raw_cad.npz",score/"truth_geometry.npz"
    np.savez_compressed(cad_file,vertices=cv,faces=cf)
    np.savez_compressed(body_file,**mesh,faces=body.faces)
    render = render_worker(shared["blender"],"render_pose",dict(cad_mesh=str(cad_file),body_mesh=str(body_file),
                                                               frames=cameras),rgb)
    if [r["id"] for r in render["frames"]] != [r["id"] for r in cameras]:
        raise ValueError("Blender frame identity differs from L5 camera layout")
    photo_hashes=[sha256(rgb/f"{row['id']}.png") for row in cameras]
    lock = lock_cameras(cameras,photo_hashes,asset["cad_sha256"])
    write_json(folder/"camera_lock.json",lock)
    observed, detections = detect_observations(cameras,rgb,detector)
    write_json(score/"all_detections.json",dict(frames=detections,weights_sha256=weights))
    g1 = runtime/"g1"
    g1.mkdir()
    obs_file = save_observations(runtime/"g1_input",cameras[:4],tuple(a[:4] for a in observed),
                                 "DWPose",raw=detections[:4],weights=weights)
    result=fit_arm(obs_file, shared["template"], g1)
    uv,visible=private_visibility(cameras,mesh["joints"],mesh["vertices"],body.faces,cv,cf)
    labels=score/"supervision.npz"
    np.savez_compressed(labels,q=q,t=t,**mesh,uv_px=uv,visible=visible)
    write_json(score/"supervision.json",dict(pose_id=source["pose_id"],split=source["split"],
        arrays_sha256=sha256(labels),source_pose_sha256=sha256(pose_path),source_certificate_sha256=sha256(proof),
        frames=cameras,frame_ids=lock["fit_ids"]+lock["score_ids"],image_sha256=photo_hashes,
        cad_sha256=asset["cad_sha256"],template_sha256=sha256(shared["template"]),
        declared_graph=certificate["declared_graph"]))
    case={k:source[k] for k in ("pose_id","furniture_id","source_family","split","pose_fingerprint","seen","parent_pose_id")}
    case.update(fit_status=result["status"],source_certificate_status=certificate["status"],
                triangulated=result["triangulated"],
                detected_views=sum(d["body_detected"] for d in detections), cad_sha256=asset["cad_sha256"],
                surface_sha256=asset["surface_sha256"],template_sha256=sha256(shared["template"]),
                scoring_sha256=sha256(score/"supervision.json"),
                source_certificate=str(proof),source_certificate_sha256=sha256(proof))
    if result["status"]=="fit":
        if verify_pose(shared["template"],g1):
            raise ValueError("G1 native pose did not reproduce the sealed original mesh")
        np.savez_compressed(runtime/"observations.npz", **encode_packet(detections[:4]))
        shutil.copyfile(g1/"triangulation.json",runtime/"triangulation.json")
        camera_digest=digest(dict(cameras=cameras[:4],cad_sha256=asset["cad_sha256"],rgb_sha256=photo_hashes[:4]))
        manifest=dict(schema=RUNTIME_SCHEMA,pose_id=source["pose_id"],furniture_id=source["furniture_id"],
                      fit_ids=lock["fit_ids"],cameras=cameras[:4],camera_sha256=camera_digest,
                      rgb_sha256=photo_hashes[:4],cad_sha256=asset["cad_sha256"],surface_sha256=asset["surface_sha256"],
                      template_sha256=case["template_sha256"],arrays_sha256=sha256(runtime/"observations.npz"),
                      triangulation_sha256=sha256(runtime/"triangulation.json"),
                      initial_sha256=sha256(g1/"coarse_pose.npz"),detector_sha256=weights)
        write_json(runtime/"observations.json",manifest)
        case["runtime_sha256"]=sha256(runtime/"observations.json")
    write_json(folder/"case.json",case)
    return case


def copy_binding(base, cad, folder):
    folder.mkdir(parents=True, exist_ok=False)
    manifest=validate_manifest(read_json(base))
    original=base.parent/manifest["assets"]["body"]["filename"]
    check_hash(original,manifest["assets"]["body"]["sha256"])
    shutil.copyfile(original,folder/original.name)
    manifest["assets"]["cad"]=asset_identity(cad,"l5_verified_original_cad")
    path=folder/"asset_manifest.json"
    write_json(path,validate_manifest(manifest))
    return path


def verify_ready_case(case,folder,catalogue,shared):
    asset=catalogue[case["furniture_id"]]
    for key in ("cad_sha256","surface_sha256"):
        if case[key]!=asset[key]:
            raise ValueError(f"L5 case {case['pose_id']} uses a different CAD or surface map")
    if case["template_sha256"]!=sha256(shared["template"]):
        raise ValueError("Wrong registered neutral template")
    doc=read_json(folder/"camera_lock.json")
    validate_camera_lock(doc)
    check_hash(folder/"scoring/supervision.json",case["scoring_sha256"])
    label=read_json(folder/"scoring/supervision.json")
    source_proof=Path(case["source_certificate"])
    check_hash(source_proof,case["source_certificate_sha256"])
    proof=read_json(source_proof)
    if (label["source_certificate_sha256"] != case["source_certificate_sha256"]
            or proof["pose_sha256"] != case["pose_fingerprint"]
            or proof["status"] != case["source_certificate_status"]
            or proof["certificate"]["status"] != case["source_certificate_status"]
            or proof["cad_sha256"] != case["cad_sha256"] or proof["template_sha256"] != case["template_sha256"]):
        raise ValueError("L5 case does not match its frozen source certificate")
    if (label["pose_id"]!=case["pose_id"] or label["split"]!=case["split"]
            or label["source_pose_sha256"]!=case["pose_fingerprint"]
            or label["frame_ids"]!=doc["fit_ids"]+doc["score_ids"]):
        raise ValueError("L5 source or score-side frame lock mismatch")
    check_hash(folder/"scoring/supervision.npz",label["arrays_sha256"])
    for name,digest_hex in zip(doc["fit_ids"]+doc["score_ids"],doc["rgb_sha256"],strict=True):
        check_hash(folder/"rgb"/f"{name}.png",digest_hex)
    if case["fit_status"]=="fit":
        rt=folder/"runtime"
        check_hash(rt/"observations.json",case["runtime_sha256"])
        ob,_,_=load_runtime(rt/"observations.json",rt/"g1/coarse_pose.npz",asset["cad"],asset["surfaces"],shared["template"])
        if (ob["pose_id"]!=case["pose_id"] or ob["furniture_id"]!=case["furniture_id"]
                or ob["cameras"]!=doc["cameras"][:4] or ob["rgb_sha256"]!=doc["rgb_sha256"][:4]):
            raise ValueError("Runtime identity or camera lock does not match the certified L5 case")


def verify_dataset_l5(protocol,dataset,output):
    manifest=read_json(dataset/"dataset.json")
    if manifest["schema"]!="azimuth-l5-dataset/1":
        raise ValueError("Expected local L5 dataset manifest")
    catalogue=resolve(dataset,manifest["catalogue"])
    check_hash(catalogue,manifest["catalogue_sha256"])
    assets,shared=get_catalogue(catalogue)
    cases=manifest["public_cases"]
    if any(row["split"]=="independent" for row in cases):
        raise ValueError("Blind samples cannot appear in the public case list")
    for row in cases:
        if row.get("case_dir") is not None:
            folder=resolve(dataset,row["case_dir"])
            verify_ready_case(row,folder,assets,shared)
        elif row.get("fit_status")=="fit":
            raise ValueError("Prepared development case is missing its artifact folder")
    blind=[]
    if manifest.get("independent_seal"):
        seal=resolve(dataset,manifest["independent_seal"]["path"])
        check_hash(seal,manifest["independent_seal"]["sha256"])
        proof=read_json(seal)
        if proof["schema"]!="azimuth-l5-blind-receipt/1" or any(
                row["split"]!="independent" or row["cad_sha256"]!=assets["l5_sofa_holdout"]["cad_sha256"]
                or not all(hex_sha(row[k]) for k in ("runtime_sha256","scoring_sha256"))
                for row in proof["cases"]):
            raise ValueError("Invalid independent custodian receipt")
        blind=proof["cases"]
    stats=check_partition(cases+blind)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(schema="azimuth-l5-dataset-receipt/1",**stats, protocol_sha256=sha256(protocol),
                           manifest_sha256=sha256(dataset/"dataset.json"),catalogue_sha256=sha256(catalogue),
                           blind_receipt_count=len(blind),blind_supervision_opened=False))
    return stats["pass_gate"]


def make_data(sources, output, *, mode, preflight=False):
    inv=read_json(sources)
    assets,shared=get_catalogue(resolve(sources.parent,inv["catalogue"]),scope=mode)
    if mode not in ("development","independent"):
        raise ValueError("Unexpected pose compilation scope")
    cases=inv["cases"]
    if not cases or any((row["split"]=="independent") != (mode=="independent") for row in cases):
        raise ValueError("Compiler may not cross the independent data boundary")
    check_partition(cases)
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    body=BodyModel(shared["template"])
    detector,weights=load_detector(shared["detector"])
    records=[]
    for row in cases:
        ident=row["pose_id"]
        record=prepare_case(row,assets[row["furniture_id"]],shared,body,detector,weights,output/ident,
                            independent=mode=="independent",preflight=preflight)
        records.append(record)
        print(ident,record["fit_status"],record["triangulated"],flush=True)
    return assets,shared,records
