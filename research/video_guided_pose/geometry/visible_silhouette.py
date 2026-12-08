"""Research-only visible silhouette refinement of a sealed standard-view G1 pose."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.fit import optimize
from azimuth.silhouette import SilhouetteFitter
from ..asset_contract import sha256
from ..assets.roundtrip import forward, read_json, write_json
from ..observations.keypoints import load_observations
from .coarse import fitting_targets


MASK_POLICY = dict(min_r_minus_b=6, min_r_minus_g=3, min_rgb_change=5,
                   min_warmth_gain=8, min_component=16)
SILHOUETTE_WEIGHT = 1.


def visible_clay_mask(rgb, empty, *, min_component=None):
    """Separate warm neutral-clay foreground from the matched grey/blue studio."""
    if rgb.shape != empty.shape or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB and empty reference must be co-registered RGB arrays")
    current, background = rgb.astype(np.int16), empty.astype(np.int16)
    warmth = current[..., 0]-current[..., 2]
    background_warmth = background[..., 0]-background[..., 2]
    cfg = MASK_POLICY
    foreground = ((warmth >= cfg["min_r_minus_b"])
                  & (current[..., 0]-current[..., 1] >= cfg["min_r_minus_g"])
                  & (np.abs(current-background).max(axis=-1) >= cfg["min_rgb_change"])
                  & (warmth-background_warmth >= cfg["min_warmth_gain"]))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
    minimum = cfg["min_component"] if min_component is None else min_component
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def rgb_array(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def extract(baseline, empty_rgb, output):
    camera_lock = baseline/"camera-lock.json"
    lock = read_json(camera_lock)
    cameras = lock["cameras"]
    section = {}
    output.mkdir(parents=True, exist_ok=False)
    for row, expected in zip(cameras, lock["rgb_sha256"], strict=True):
        name = row["id"]
        photo, empty = baseline/"rgb"/f"{name}.png", empty_rgb/f"{name}.png"
        if sha256(photo) != expected:
            raise ValueError(f"RGB hash mismatch for {name}")
        rgb, bg = rgb_array(photo), rgb_array(empty)
        if rgb.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Unexpected source resolution for {name}")
        mask = visible_clay_mask(rgb, bg)
        count = int(mask.sum())
        fraction = float(mask.mean())
        # Fail closed on empty or grossly flooded masks. Visual review covers contact edges.
        accepted = count >= 250 and fraction <= .35
        path = output/f"{name}.png"
        Image.fromarray(mask.astype(np.uint8)*255).save(path)
        colored = rgb.copy()
        colored[mask] = (.65*rgb[mask]+.35*np.array([0, 240, 138])).astype(np.uint8)
        boundary = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
        colored[boundary] = [12, 240, 130]
        Image.fromarray(colored).save(output/f"{name}-overlay.png")
        section[name] = dict(included=accepted, reason="studio_foreground" if accepted else "mask_area_out_of_range",
                             pixels=count, frame_fraction=fraction,
                             empty_sha256=sha256(empty), rgb_sha256=expected, mask_sha256=sha256(path))
    write_json(output/"masks.json",dict(camera_sha256=sha256(camera_lock), policy=MASK_POLICY, views=section))


def fit(baseline, masks_dir, cad, cad_sha256, template, output):
    first=baseline/"first"
    sealed = read_json(baseline/"first-seal.json")
    obs = first/"observations/observations.json"
    triangulation, start = first/"triangulation.json", first/"coarse_pose.npz"
    used = (obs,obs.with_suffix(".npz"),triangulation,start,first/"fit.json")
    for path in used:
        if sha256(path) != sealed[str(path.resolve())]:
            raise ValueError(f"Sealed G1 file mismatch for {path.name}")
    if sha256(template) != read_json(first/"fit.json")["template_sha256"] or sha256(cad) != cad_sha256:
        raise ValueError("Template or CAD mismatch")
    mask_receipt=read_json(masks_dir/"masks.json")
    camera_lock=baseline/"camera-lock.json"
    if (sha256(camera_lock) != mask_receipt["camera_sha256"]
            or read_json(camera_lock)["cameras"] != read_json(obs)["cameras"]):
        raise ValueError("Masks and frozen G1 must use the same cameras")
    cameras,xy,confidence,_=load_observations(obs,expected_views=3)
    targets=fitting_targets(cameras,xy,confidence,read_json(triangulation))
    selected=[c for c in cameras if mask_receipt["views"][c.id]["included"]]
    masks={}
    for c in selected:
        path=masks_dir/f"{c.id}.png"
        if sha256(path) != mask_receipt["views"][c.id]["mask_sha256"]:
            raise ValueError(f"Mask hash mismatch for {c.id}")
        with Image.open(path) as mask:
            masks[c.id]=np.array(mask)
    with np.load(cad,allow_pickle=False) as packet:
        mesh=(packet["vertices"],packet["faces"])
    body=BodyModel(template)
    fitter=SilhouetteFitter(selected,masks,body.faces,cad_mesh=mesh)
    q,t=load_pose(start)
    prior=forward(body,q,t,np.eye(4))
    output.mkdir(parents=True,exist_ok=False)
    before=fitter.metrics(prior["vertices"],output/"rendered-g1-mask")
    trace=[]
    started=perf_counter()
    fitted,translation=optimize(body,targets,torch.from_numpy(q),torch.from_numpy(t),
                                silhouette=fitter,silhouette_weight=SILHOUETTE_WEIGHT,
                                silhouette_only=True,silhouette_trace=trace)
    elapsed=perf_counter()-started
    q,t=fitted.numpy(),translation.numpy()
    if not np.isfinite(q).all() or not np.isfinite(t).all():
        raise ValueError("Nonfinite silhouette update")
    predicted=forward(body,q,t,np.eye(4))
    save_pose(output/"coarse_pose.npz",q,t)
    np.savez_compressed(output/"coarse_geometry.npz",**predicted,faces=body.faces,q_native=q,t_native_m=t)
    after=fitter.metrics(predicted["vertices"],output/"rendered-candidate-mask")
    write_json(output/"fit.json",dict(runtime_input_sha256={str(p):sha256(p) for p in used},
               selected_views=[c.id for c in selected],keypoint_views=[c.id for c in cameras],
               masks_sha256=sha256(masks_dir/"masks.json"),cad_sha256=cad_sha256,template_sha256=sha256(template),
               extra_budget=[25]*4,weight=SILHOUETTE_WEIGHT, rounds=trace, seconds=elapsed,
               mask_fit_g1=before,mask_fit_candidate=after,training_updates=0,
               coarse_pose_sha256=sha256(output/"coarse_pose.npz"),
               coarse_geometry_sha256=sha256(output/"coarse_geometry.npz")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for name, options in (("extract",("empty-rgb",)), ("fit",("mask-dir","cad-mesh","template"))):
        stage=sub.add_parser(name)
        for key in ("baseline","output",*options):
            stage.add_argument("--"+key,type=Path,required=True)
        if name=="fit":
            stage.add_argument("--cad-sha256",required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.action=="extract":
        extract(args.baseline,args.empty_rgb,args.output)
    else:
        fit(args.baseline,args.mask_dir,args.cad_mesh,args.cad_sha256,args.template,args.output)


if __name__=="__main__":
    main()
