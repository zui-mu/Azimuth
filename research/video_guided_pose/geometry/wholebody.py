"""Three-view runtime compilation, RGB-only silhouette fitting and feature assembly."""
from collections import Counter
from math import ceil
from pathlib import Path
from shutil import copytree
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.fit import optimize
from azimuth.silhouette import SilhouetteFitter, _resize_mask, _visible_boundary
from ..asset_contract import sha256
from ..assets.roundtrip import forward, read_json, write_json
from ..camera.media import read_bgr, render_worker
from ..camera.track import WIDTH, HEIGHT
from ..dataset.contracts import check_hash
from ..dataset.l5 import get_catalogue, resolve
from ..dataset.l5_contract import check_partition, digest, surface_regions, validate_camera_lock, verify_camera_digest
from ..model.features import closest_features
from ..observations.keypoints import JOINT_IDS, POINT_NAMES, load_detector, load_observations, save_observations
from .coarse import fit_calibrated, fitting_targets
from .visible_silhouette import MASK_POLICY, rgb_array, visible_clay_mask
from .static_optics import StaticSilhouetteFitter, camera_from_static_record, mask_quality


def roster(dataset):
    manifest = read_json(dataset/"dataset.json")
    path = resolve(dataset,manifest["catalogue"])
    check_hash(path,manifest["catalogue_sha256"])
    assets, shared = get_catalogue(path)
    cases = manifest["public_cases"]
    check_partition(cases)
    if Counter(row["split"] for row in cases) != {"train":20,"validation":6}:
        raise ValueError("Expected the public 20/6 L5 split")
    return cases, assets, shared


def job_spec(case, dataset, asset, shared):
    source = resolve(dataset,case["case_dir"])
    lock = read_json(source/"camera_lock.json")
    validate_camera_lock(lock)
    if lock["cad_sha256"] != asset["cad_sha256"]:
        raise ValueError("Mismatched original CAD")
    rows = lock["cameras"][:3]
    return dict(cameras=rows, rgb_sha256=lock["rgb_sha256"][:3], cad_sha256=asset["cad_sha256"],
                camera_sha256=digest(dict(cameras=rows,rgb_sha256=lock["rgb_sha256"][:3],
                                           cad_sha256=asset["cad_sha256"])),
                rgb=[str(source/"rgb"/f"{r['id']}.png") for r in rows],
                cad=str(asset["cad"]),surfaces=str(asset["surfaces"]),surface_sha256=asset["surface_sha256"],
                template=str(shared["template"]),template_sha256=case["template_sha256"],
                detector=str(shared["detector"]),blender=str(shared["blender"]))


def camera_key(row):
    return digest({key:row[key] for key in ("K","R","t","width","height")})[:24]


def render_backgrounds(jobs, root):
    batches = {}
    for job in jobs:
        mesh,frames = batches.setdefault(job["cad_sha256"],(job,{}))
        for row in job["cameras"]:
            key = camera_key(row)
            frames[key] = dict(row,id=key)
    for identity,(job,frames) in batches.items():
        dest = root/identity
        dest.mkdir(parents=True,exist_ok=True)
        index = dest/"render-index.json"
        pending = []
        saved = read_json(index) if index.exists() else {}
        for key,row in frames.items():
            path = dest/f"{key}.png"
            if key in saved:
                check_hash(path,saved[key])
            else:
                pending.append(row)
        if pending:
            v,f,_ = surface_regions(Path(job["cad"]),Path(job["surfaces"]))
            mesh_path = dest/"cad.npz"
            np.savez_compressed(mesh_path,vertices=v,faces=f)
            receipt = render_worker(job["blender"],"render_empty",dict(cad_mesh=str(mesh_path),frames=pending),dest)
            for row in pending:
                saved[row["id"]] = sha256(dest/f"{row['id']}.png")
            write_json(index,saved)
            write_json(dest/"last-render.json",receipt)
            print(identity[:12],"empty RGB",len(pending),flush=True)


def bind(job, cache, *, static_views=None):
    if static_views is None:
        verify_camera_digest(job,3)
    else:
        verify_camera_digest(job,3,camera_reader=camera_from_static_record)
    if len({row["id"] for row in job["cameras"]}) != 3 or len(job["rgb"]) != 3:
        raise ValueError("Three distinct calibrated views required")
    for path,h in zip(job["rgb"],job["rgb_sha256"],strict=True):
        check_hash(Path(path),h)
    for name in ("cad","surfaces","template"):
        hash_key = "surface_sha256" if name == "surfaces" else name+"_sha256"
        check_hash(Path(job[name]),job[hash_key])
    if cache:
        index = read_json(cache/job["cad_sha256"]/"render-index.json")
        empty = [cache/job["cad_sha256"]/f"{camera_key(row)}.png" for row in job["cameras"]]
        hashes = [index[camera_key(row)] for row in job["cameras"]]
    else:
        empty = list(map(Path,job["empty_rgb"]))
        hashes = job["empty_sha256"]
    for path,h in zip(empty,hashes,strict=True):
        check_hash(path,h)
    return empty, hashes


def g1_data(job, output, cached, static_views=None):
    if cached is not None:
        runtime,sidecar = cached
        check_hash(runtime/"runtime.json",sidecar["runtime_sha256"])
        receipt = read_json(runtime/"runtime.json")
        for p,h in receipt["seal"].items():
            check_hash(runtime/p,h)
        source = read_json(runtime/"views.json")
        if source["cameras"] != job["cameras"] or source["rgb_hashes"] != job["rgb_sha256"]:
            raise ValueError("Mismatched cached observations")
        for name in ("observations","g1"):
            copytree(runtime/name,output/name)
        write_json(output/"views.json",source)
        return
    from unified_v1._core.frontend_quality import POINT_NAMES as NAMES, POINT_INDICES
    from unified_v1._core.keypoint_observation import observation
    from unified_v1._core.triangulation import group, local_cameras

    detector,weights = load_detector(Path(job["detector"]))
    cameras = local_cameras(job["cameras"],{"world_from_furniture":np.eye(4).tolist()})
    observed = []
    for camera,path,h in zip(cameras,job["rgb"],job["rgb_sha256"],strict=True):
        image = (read_bgr(Path(path)) if static_views is None else
                 read_bgr(Path(path), width=camera["width"], height=camera["height"]))
        result = detector.infer(image)
        xy,conf = result[:2] if result is not None else (None,None)
        points = {name:observation(xy,conf,index,camera,.3)
                  for name,index in zip(NAMES,POINT_INDICES,strict=True)}
        observed.append(dict(camera_id=camera["id"],points=points,rgb_sha256=h))
    native_observed = None
    work_rows = job["cameras"]
    if static_views is not None:
        native_observed = observed
        work_rows = [view.work for view in static_views]
        observed = [dict(raw, points={
            name: dict(point, pixel=view.pixels(point["pixel"]).tolist()) if point["pixel"] is not None else point
            for name, point in raw["points"].items()})
            for raw, view in zip(native_observed, static_views, strict=True)]
        cameras = local_cameras(work_rows,{"world_from_furniture":np.eye(4).tolist()})
    fused = group(cameras,observed,NAMES)
    names = [n.replace("_wrist","_body_wrist") if n.endswith("_wrist") else n for n in POINT_NAMES]
    rows = [[view["points"][n] for n in names] for view in observed]
    packets = (np.asarray([[r["pixel"] or [np.nan,np.nan] for r in row] for row in rows]),
               np.asarray([[r["visibility"] or 0. for r in row] for row in rows]),
               np.asarray([[r["valid"] for r in row] for row in rows]))
    path = save_observations(output/"observations",work_rows,packets,"DWPose",weights=weights)
    (output/"g1").mkdir()
    data = (load_observations(path,expected_views=3) if static_views is None else
            load_observations(path,expected_views=3,camera_reader=camera_from_static_record))
    fit_calibrated(path,Path(job["template"]),output/"g1",data)
    packet = dict(observed=observed,triangulation=fused,cameras=work_rows,rgb_hashes=job["rgb_sha256"])
    if native_observed is not None:
        packet.update(native_observed=native_observed, native_cameras=job["cameras"])
    write_json(output/"views.json",packet)


def contour_feature(camera, predicted, expected):
    """Pixel-normalized symmetric contour residual summary and a validity bit."""
    a, b = _visible_boundary(predicted), _visible_boundary(expected)
    if not len(a) or not len(b):
        return np.zeros(8,dtype=np.float32)
    from scipy.spatial import cKDTree

    scale = np.asarray([predicted.shape[1],predicted.shape[0]])
    a,b = a/scale,b/scale
    distance,idx = cKDTree(b).query(a)
    reverse = cKDTree(a).query(b)[0]
    delta = b[idx]-a
    iou = np.count_nonzero(predicted & expected)/np.count_nonzero(predicted | expected)
    return np.asarray([*delta.mean(0),*delta.std(0),distance.mean(),reverse.mean(),iou,1.],dtype=np.float32)


def encode(body, q, t, vertices, joints, cad, observations, tri, fitter, masks, fused):
    cameras, xy, confidence, valid = observations
    points = np.zeros((22,3))
    support = np.zeros(22,dtype=bool)
    counts = np.zeros(22)
    for j,n in zip(JOINT_IDS,POINT_NAMES,strict=True):
        row = tri[n]
        if row["point_m"] is not None:
            points[j] = row["point_m"]
            counts[j] = len(row["support"])/3.
            support[j] = len(row["support"]) >= 2
    offset,normal,on_surface = closest_features(*cad,joints[:22])
    nodes = np.column_stack((q[:22],joints[:22],offset,normal,on_surface,
                             np.broadcast_to(np.ptp(cad[0],axis=0),(22,3)),
                             np.where(support[:,None],points-joints[:22],0.),support,counts))
    views = np.zeros((3,22,8),dtype=np.float32)
    present = np.zeros((3,22),dtype=bool)
    contour = np.zeros((3,8),dtype=np.float32)
    rendered = fitter.render_masks(vertices,width=320) if fitter else {}
    for i,cam in enumerate(cameras):
        selected = valid[i] & np.array([cam.id in tri[n]["support"] for n in POINT_NAMES])
        uv = np.where(selected[:,None],xy[i],0.)
        ray = np.column_stack((uv,np.ones(len(uv)))) @ np.linalg.inv(cam.K).T
        bearing = ray @ cam.R
        bearing /= np.linalg.norm(bearing,axis=-1,keepdims=True).clip(1e-8)
        projected, z = map(np.asarray, zip(*(cam.project(p) for p in joints[JOINT_IDS])))
        selected &= z > .04
        values = np.column_stack((ray[:,:2],bearing,(uv-projected)/[cam.width,cam.height],confidence[i]))
        views[i,JOINT_IDS] = np.where(selected[:,None],values,0.)
        present[i,JOINT_IDS] = selected
        if cam.id in rendered:
            predicted = rendered[cam.id]
            h,w = predicted.shape
            expected = (_resize_mask(masks[cam.id],w,h) if isinstance(fitter, StaticSilhouetteFitter) else
                        cv2.resize(masks[cam.id].astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0)
            contour[i] = contour_feature(cam,predicted,expected)
    distal = []
    for side in ("left","right"):
        for group in (("hand_wrist","index_mcp","pinky_mcp"),("heel","forefoot")):
            distal.append(all((row:=fused[f"{side}_{k}"])["valid"] and len(row["used_views"])>=2
                              and not row["held_out_conflict"] for k in group))
    return dict(q=q,t=t,nodes=nodes.astype(np.float32),views=views,valid=present,contour=contour,
                points=points.astype(np.float32),support=support,distal=np.asarray(distal,dtype=bool))


def compile_runtime(job, output, *, cache=None, cached=None, pose_policy=None, static_views=None):
    """Low-level primitive. ``pose_policy=None`` keeps the frozen Raw_A branch."""
    if static_views is not None and (cache is not None or cached is not None):
        raise ValueError("Static optics requires matched, explicitly bound source images")
    empty, hashes = bind(job,cache,static_views=static_views)
    output.mkdir(parents=True,exist_ok=False)
    started = perf_counter()
    g1_data(job,output,cached,static_views)
    obs = output/"observations/observations.json"
    data = (load_observations(obs,expected_views=3) if static_views is None else
            load_observations(obs,expected_views=3,camera_reader=camera_from_static_record))
    if read_json(output/"g1/fit.json")["status"] != "fit":
        raise ValueError("Not enough calibrated G1 evidence")
    cams,xy,confidence,_ = data
    tri = read_json(output/"g1/triangulation.json")
    q,t = load_pose(output/"g1/coarse_pose.npz")
    template = Path(job["template"])
    body = BodyModel(template)
    cad = surface_regions(Path(job["cad"]),Path(job["surfaces"]))[:2]
    masks,quality = {},{}
    mask_dir = output/"masks"
    mask_dir.mkdir()
    for index,(cam,path,bg) in enumerate(zip(cams,job["rgb"],empty,strict=True)):
        rgb,bkg = rgb_array(path),rgb_array(bg)
        kp = xy[index,data[3][index]]
        if static_views is None:
            if rgb.shape[:2] != (cam.height,cam.width):
                raise ValueError("Invalid calibrated RGB dimensions")
            mask = visible_clay_mask(rgb,bkg)
            count = int(mask.sum())
            near = cv2.dilate(mask.astype(np.uint8),np.ones((29,29),dtype=np.uint8))
            kp = np.clip(np.rint(kp).astype(int),[0,0],[cam.width-1,cam.height-1])
            overlap = int(near[kp[:,1],kp[:,0]].sum())
            quality[cam.id] = dict(included=count>=250 and mask.mean()<=.35 and overlap>=2,
                                   pixels=count,valid_keypoints_near_mask=overlap)
            work_mask = mask
        else:
            view = static_views[index]
            minimum = max(1,ceil(MASK_POLICY["min_component"]*rgb.shape[0]*rgb.shape[1]/(WIDTH*HEIGHT)))
            mask = visible_clay_mask(rgb,bkg,min_component=minimum)
            quality[cam.id] = mask_quality(view,mask,kp)
            work_mask = view.mask_to_work(mask)
            if not work_mask.any():
                quality[cam.id]["included"] = False
            Image.fromarray(mask.astype(np.uint8)*255).save(mask_dir/f"{cam.id}-native.png")
        Image.fromarray(work_mask.astype(np.uint8)*255).save(mask_dir/f"{cam.id}.png")
        overlay = rgb.copy()
        overlay[mask] = (.7*rgb[mask]+.3*np.asarray([0,250,160])).astype(np.uint8)
        Image.fromarray(overlay).save(mask_dir/f"{cam.id}-overlay.png")
        if quality[cam.id]["included"]:
            masks[cam.id] = work_mask
    fitter = None
    if masks:
        selected = [camera for camera in cams if camera.id in masks]
        fitter = (SilhouetteFitter(selected,masks,body.faces,cad_mesh=cad) if static_views is None else
                  StaticSilhouetteFitter(selected,masks,body.faces,cad,static_views))
    trace = []
    prior = forward(body,q,t,np.eye(4))
    before = fitter.metrics(prior["vertices"],width=320) if fitter else {}
    contour = {"policy": pose_policy or "raw_a", "selected_branch": "raw_a"}
    contour_out = contour
    if fitter and (pose_policy or "raw_a") == "raw_a":
        # Frozen baseline path, byte-identical to the historical behaviour.
        targets = fitting_targets(cams,xy,confidence,tri)
        fitted,shift = optimize(body,targets,torch.from_numpy(q),torch.from_numpy(t),silhouette=fitter,
                                silhouette_weight=1.,silhouette_only=True,silhouette_trace=trace)
        q,t = fitted.numpy(),shift.numpy()
    elif fitter:
        from calibrated_pose.contract import ObservationContract
        from calibrated_pose import m1_runtime
        state,digest = m1_runtime.load_calibrator()
        contract = ObservationContract.identity(cams,xy,confidence,data[3])
        solved = m1_runtime.solve(contract,masks,cad,body,policy=pose_policy,state=state,
                                  weights_sha256=digest, fitter=fitter if static_views is not None else None)
        q,t = solved["q"],solved["t"]
        contour_out = m1_runtime.jsonable(solved["receipt"])
    result = forward(body,q,t,np.eye(4))
    save_pose(output/"baseline.npz",q,t)
    np.savez_compressed(output/"baseline-mesh.npz",**result,faces=body.faces,q_native=q,t_native_m=t)
    fused = read_json(output/"views.json")["triangulation"]["points"]
    features = encode(body,q,t,result["vertices"],result["joints"],cad,data,tri,fitter,masks,fused)
    if not all(np.isfinite(v).all() for v in features.values()):
        raise ValueError("Nonfinite whole-body features")
    np.savez_compressed(output/"features.npz",**features)
    if static_views is not None:
        write_json(output/"optics.json",dict(schema="azimuth-static-optics/1",
            bindings=[dict(view.receipt(), rgb_sha256=rgb, empty_sha256=empty_sha)
                      for view,rgb,empty_sha in zip(static_views,job["rgb_sha256"],hashes,strict=True)]))
    write_json(output/"runtime.json",dict(schema="azimuth-three-view-wholebody/1",inputs=job,
        empty_rgb=[str(p) for p in empty],empty_sha256=hashes,mask_policy=MASK_POLICY,quality=quality,
        detector_sha256=read_json(obs)["weights_sha256"],silhouette_before=before,
        silhouette_after=fitter.metrics(result["vertices"],width=320) if fitter else {},
        contour=contour_out,
        iterations=trace,seconds=perf_counter()-started,
        seal={p.relative_to(output).as_posix():sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}))
    return quality


def compile_batch(dataset, run, cached_run=None, *, empty_only=False, pose_policy=None):
    if pose_policy is None:
        # This is the promoted contour entry: resolve to the registered default
        # (or AZIMUTH_POSE_POLICY) rather than silently keeping the old branch.
        from calibrated_pose import m1_runtime
        pose_policy = m1_runtime.resolve_policy(None, contour=True)
    cases, assets, shared = roster(dataset)
    jobs = [job_spec(case,dataset,assets[case["furniture_id"]],shared) for case in cases]
    cache = run/"empty"
    render_backgrounds(jobs,cache)
    if empty_only:
        return
    prior = read_json(cached_run/"compile-receipt.json") if cached_run else None
    if prior and prior["dataset_sha256"] != sha256(dataset/"dataset.json"):
        raise ValueError("Cached G1 belongs to a different roster")
    result = {}
    for case,job in zip(cases,jobs,strict=True):
        key = case["pose_id"]
        output = run/"runtime"/key
        cached = (cached_run/"cases"/key,prior["rows"][key]) if prior else None
        quality = compile_runtime(job,output,cache=cache,cached=cached,pose_policy=pose_policy)
        result[key] = dict(split=case["split"],views=sum(x["included"] for x in quality.values()),
                           runtime_sha256=sha256(output/"runtime.json"))
        print(key,result[key]["views"],"accepted contours",flush=True)
    for split in ("train","validation"):
        if not any(row["views"] for row in result.values() if row["split"] == split):
            raise ValueError(f"No reliable silhouette in {split} split")
    write_json(run/"batch.json",dict(dataset_sha256=sha256(dataset/"dataset.json"),rows=result,
                                   private_opened=False))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--cached-g1",type=Path)
    parser.add_argument("--empty-only",action="store_true")
    parser.add_argument("--pose-policy",choices=("raw_a","m1"),default=None,
                        help="contour-stage pose policy; raw_a is the frozen baseline and rollback target")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    compile_batch(args.dataset.resolve(),args.run.resolve(),args.cached_g1,
                  empty_only=args.empty_only,pose_policy=args.pose_policy)


if __name__ == "__main__":
    main()
