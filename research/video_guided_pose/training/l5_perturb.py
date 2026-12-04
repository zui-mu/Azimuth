"""Registered N2 observation perturbations and score-only calibrated crop."""

from hashlib import sha256 as hash_bytes
import shutil

import numpy as np

from ..asset_contract import sha256
from ..assets.roundtrip import write_json
from ..camera.track import HEIGHT, INTRINSICS, WIDTH
from ..dataset.l5_contract import load_runtime
from ..geometry.coarse import fit_arm, verify_pose
from ..observations.keypoints import CONFIDENCE_MIN, INDICES, save_observations

N2_SEED = 4321
N2_SHIFTS_PX = (-6, -3, 3, 6)
N2_CONFIDENCE_SCALE = .7


def n2_packet(clean, pose_id, occurrence, *, seed=N2_SEED, shifts=N2_SHIFTS_PX,
              confidence_scale=N2_CONFIDENCE_SCALE):
    """One deterministic variant. Caller pre-registers every other occurrence as clean."""
    key=hash_bytes(f"{seed}/{pose_id}/{occurrence}".encode("utf-8")).digest()
    rng=np.random.default_rng(int.from_bytes(key[:8],"little"))
    joints=np.asarray((5,7,9) if rng.integers(2)==0 else (6,8,10))
    delta=rng.choice(shifts,size=2)
    view=int(rng.integers(4))
    packet={k:v.copy() for k,v in clean.items()}
    packet["uv_px"][:,joints]+=delta
    packet["confidence"][:,joints]*=confidence_scale
    in_frame=(packet["uv_px"]>=0).all(axis=-1) & (packet["uv_px"]<[WIDTH,HEIGHT]).all(axis=-1)
    packet["valid"]&=in_frame & (packet["confidence"]>=CONFIDENCE_MIN)
    packet["valid"][view,joints]=False
    return packet,dict(status="perturbed",pose_id=pose_id,occurrence=occurrence,seed=seed,
                       joint_indices=joints.tolist(),delta_px=delta.tolist(),drop_view=view,
                       confidence_scale=confidence_scale)


def crop_roundtrip(uv,scale,shift):
    if not np.isfinite(scale) or scale<=0 or np.shape(shift)!=(2,) or not np.isfinite(shift).all():
        raise ValueError("Invalid score-only pixel transform")
    shift=np.asarray(shift)
    transform=np.array([[scale,0.,shift[0]],[0.,scale,shift[1]],[0.,0.,1.]])
    points=np.asarray(uv)*scale+shift
    mask=(points>=0).all(axis=-1) & (points<[WIDTH,HEIGHT]).all(axis=-1)
    return points,mask,transform@INTRINSICS


def regenerate_n2(observations,initial,assets,occurrence,output):
    doc,clean,_=load_runtime(observations,initial,assets["cad"],assets["surfaces"],assets["template"])
    packet,receipt=n2_packet(clean,doc["pose_id"],occurrence)
    output.mkdir(parents=True,exist_ok=False)
    target=output/"g1"
    target.mkdir()
    d=tuple(packet[key][:,INDICES] for key in ("uv_px","confidence","valid"))
    g1_in=save_observations(output/"g1_input",doc["cameras"],d,"L5 N2 cached detector")
    result=fit_arm(g1_in,assets["template"],target)
    receipt.update(g1_status=result["status"],source_observations_sha256=sha256(observations),
                   fallback="none" if result["status"]=="fit" else "same_clean_pose_identity")
    write_json(output/"perturbation.json",receipt)
    if result["status"]!="fit":
        return receipt
    if verify_pose(assets["template"],target):
        raise ValueError("Perturbed L5 G1 failed sequential verification")
    np.savez_compressed(output/"observations.npz",**packet)
    shutil.copyfile(target/"triangulation.json",output/"triangulation.json")
    doc.update(arrays_sha256=sha256(output/"observations.npz"),initial_sha256=sha256(target/"coarse_pose.npz"),
               triangulation_sha256=sha256(output/"triangulation.json"))
    write_json(output/"observations.json",doc)
    return receipt
