"""Attribute matched RGB silhouette edges to five SMPL-X body regions."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from azimuth.silhouette import SilhouetteFitter, _resize_mask, _visible_boundary
from ..asset_contract import BONE_NAMES, sha256
from ..assets.roundtrip import read_json, write_json
from ..camera.track import camera_from_record
from ..dataset.l5_contract import surface_regions
from ..dataset.contracts import check_hash


PART_NAMES = ("torso","left_arm","right_arm","left_leg","right_leg")
FIELDS = ("dx_mean_px","dy_mean_px","distance_mean_px","distance_p90_px",
          "distance_rms_px","match_count","match_fraction","valid")
MAX_DISTANCE_PX = 24.
MIN_MATCH = 8
MIN_FRACTION = .25
AMBIGUITY_PX = 4.
WIDTH = 320
COLORS = [(245,202,75),(28,209,230),(247,118,166),(119,220,97),(181,142,250)]


def joint_parts():
    labels = np.zeros(len(BONE_NAMES),dtype=np.int64)
    for i,name in enumerate(BONE_NAMES):
        side = name[-1]
        if side not in ("L","R") or name.startswith("eye"):
            continue
        leg = name.startswith(("hip","knee","ankle","foot"))
        labels[i] = (3 if leg else 1) + (side=="R")
    return labels


def skinned_parts(body):
    weights=body.weights.numpy()
    grouped=np.column_stack([weights[:,joint_parts()==i].sum(axis=1) for i in range(5)])
    part=grouped.argmax(axis=1)
    tri=grouped[body.faces].mean(axis=1)
    winner=tri.argmax(axis=1)
    certain=(tri.max(axis=1)>=.66) & ((part[body.faces]==winner[:,None]).sum(axis=1)>=2)
    return part,np.where(certain,winner,-1)


def match_parts(model,rgb,labels,scale):
    """Match to the RGB boundary; withhold edges with competing part claims."""
    result=np.zeros((5,len(FIELDS)),dtype=np.float32)
    if not len(model) or not len(rgb):
        return result,np.empty((0,3),dtype=int)
    a,b=model*scale,rgb*scale
    observed_dist,observed_idx=cKDTree(a).query(b)
    claimed=labels[observed_idx]
    dist,idx=cKDTree(b).query(a)
    pairs=[]
    for part in range(5):
        region=labels==part
        source=np.flatnonzero(region & (dist<=MAX_DISTANCE_PX) & (claimed[idx]==part))
        if len(source) and np.any(~region):
            competitor=cKDTree(a[~region]).query(b[idx[source]])[0]
            source=source[competitor>observed_dist[idx[source]]+AMBIGUITY_PX]
        # Count a target pixel once, preferring the closest model edge.
        if len(source):
            closest=source[np.argsort(dist[source],kind="stable")]
            source=closest[np.unique(idx[closest],return_index=True)[1]]
        n=len(source)
        fraction=n/max(1,int(region.sum()))
        if n<MIN_MATCH or fraction<MIN_FRACTION:
            continue
        delta=b[idx[source]]-a[source]
        d=dist[source]
        result[part]=[*delta.mean(axis=0),d.mean(),np.quantile(d,.9),np.sqrt(np.mean(d*d)),n,fraction,1.]
        pairs.extend((i,j,part) for i,j in zip(source,idx[source],strict=True))
    return result,np.asarray(pairs,dtype=int).reshape(-1,3)


def compile_parts(body,folder,receipt,output,*,overlay=False):
    """Read only frozen RGB masks, the baseline mesh, registered CAD and cameras."""
    job=receipt["inputs"]
    for path,h in zip(job["rgb"],job["rgb_sha256"],strict=True):
        check_hash(Path(path),h)
    check_hash(Path(job["cad"]),job["cad_sha256"])
    check_hash(Path(job["surfaces"]),job["surface_sha256"])
    cad=surface_regions(Path(job["cad"]),Path(job["surfaces"]))[:2]
    pose=folder/"baseline-mesh.npz"
    check_hash(pose,receipt["seal"]["baseline-mesh.npz"])
    with np.load(pose,allow_pickle=False) as mesh:
        if not np.array_equal(mesh["faces"],body.faces):
            raise ValueError("Baseline contour topology mismatch")
        vertices=mesh["vertices"]
    cameras=[camera_from_record(row) for row in job["cameras"]]
    masks={}
    for cam in cameras:
        if receipt["quality"][cam.id]["included"]:
            name=f"masks/{cam.id}.png"
            check_hash(folder/name,receipt["seal"][name])
            with Image.open(folder/name) as mask:
                masks[cam.id]=np.asarray(mask)>0
    _,face_parts=skinned_parts(body)
    selected=[cam for cam in cameras if cam.id in masks]
    fitter=SilhouetteFitter(selected,masks,body.faces,cad_mesh=cad) if selected else None
    features=np.zeros((3,5,len(FIELDS)),dtype=np.float32)
    visible=np.zeros((3,len(vertices)),dtype=bool)
    output.mkdir(parents=True,exist_ok=False)
    for i,cam in enumerate(cameras):
        if cam.id not in masks:
            continue
        mask,owner,_,_=fitter._rasterize(cam,vertices,WIDTH,need_owners=True)
        h,w=mask.shape
        target=_resize_mask(masks[cam.id],w,h)
        a,b=_visible_boundary(mask),_visible_boundary(target)
        # Reject a silhouette segment where the occluded side itself has a
        # rasterized body face. Its contour may be controlled by CAD depth.
        hidden=(~mask)&(owner<len(body.faces))
        border=cv2.dilate(hidden.astype(np.uint8),np.ones((3,3),dtype=np.uint8))>0
        a=a[~border[a[:,1],a[:,0]]]
        labels=face_parts[owner[a[:,1],a[:,0]]]
        scale=np.array([cam.width/w,cam.height/h])
        features[i],pairs=match_parts(a,b,labels,scale)
        overlap=mask&target
        if overlap.any():
            faces=np.unique(owner[overlap])
            faces=faces[face_parts[faces]>=0]
            visible[i,body.faces[faces].ravel()]=True
        if overlay:
            from PIL import ImageDraw

            with Image.open(job["rgb"][i]) as image:
                panel=image.convert("RGB")
            pen=ImageDraw.Draw(panel)
            for ia,ib,part in pairs:
                u=(a[ia]+.5)*scale
                v=(b[ib]+.5)*scale
                pen.line((*u,*v),fill=COLORS[part],width=2)
                pen.ellipse((*list(v-2),*list(v+2)),fill=COLORS[part])
            panel.save(output/f"view-{i+1}.png")
    np.savez_compressed(output/"parts.npz",part_contour=features,visible=visible)
    write_json(output/"parts.json",dict(schema="azimuth-part-contours/1",fields=FIELDS,parts=PART_NAMES,
        settings=dict(width=WIDTH,max_distance_px=MAX_DISTANCE_PX,min_count=MIN_MATCH,
                      min_fraction=MIN_FRACTION,ambiguity_px=AMBIGUITY_PX),
        frames=[c.id for c in cameras],raw_px_records=features.tolist(),
        runtime_sha256=sha256(folder/"runtime.json"),sha256=sha256(output/"parts.npz")))
    return features,visible

