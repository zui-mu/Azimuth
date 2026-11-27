"""Analytically re-anchor a seated ground support without moving the pelvis."""

import numpy as np
from scipy.spatial.transform import Rotation

from .acceptance import contact_measurement
from .fold_diagnostics import _crossing
from .geometry import SURFACE_EPS_M
from .seeds import _FORWARD, _leg_frames
from .solver_core import SparseSkin
from .toe_intrinsic import _MAX_NORMAL_EXCURSION_MM, _MAX_SEGMENT_MM


def can_reanchor_left_sole(report, contacts):
    """Reserve an analytical attempt only for an otherwise viable seated candidate."""
    if (report["cad"]["status"]!="pass" or report["ground_min_mm"] < -1000*SURFACE_EPS_M or
            any(report["checks"][k]!="pass" for k in ("contacts","support","naturalness"))):
        return False
    supports = {(c["body_part"],c["surface"]) for c in contacts if c["role"]=="support"}
    if ("left_sole","ground") not in supports or not any(part=="pelvis" for part,_ in supports):
        return False
    evidence = report["self_intersection"]
    blocked = {tuple(pair) for pair in evidence["new_pairs"]}
    shallow = {tuple(row["pair"]) for row in evidence.get("intrinsic_toe_audit",[])
               if row["knee_joint_id"]==4 and row["reason"]=="outside_shallow_bounds"}
    return bool(blocked and blocked<=shallow)


def reanchor_left_sole(body,q,t,cad,contacts,report):
    """Choose a forward ankle target and keep the posed foot orientation."""
    rows = report["self_intersection"]["intrinsic_toe_audit"]
    triangles = body.faces[np.asarray([r["pair"] for r in rows]).ravel()].reshape(-1,2,3)
    feet = {c["body_part"]:c["samples"] for c in contacts
            if c["surface"]=="ground" and c["role"]=="support" and c["body_part"].endswith("_sole")}
    ids = np.unique(np.concatenate([triangles.ravel(),*(c["samples"] for c in contacts)]))
    triangle_slots = np.searchsorted(ids,triangles)
    sole_slots = {name:np.searchsorted(ids,foot) for name,foot in feet.items()}
    sparse_contacts = [{**c,"samples":np.searchsorted(ids,c["samples"])} for c in contacts]
    skin = SparseSkin(body,ids)
    _, joints = skin.evaluate(q[None],t[None])
    axes = body.model_to_chair.numpy().astype(float)
    rest = body.rest_joints.numpy() @ axes.T
    base = axes @ Rotation.from_rotvec(q).as_matrix() @ axes.T
    world_foot = base[0] @ base[1] @ base[4] @ base[7]
    joints = joints[0]
    thigh, shin = rest[4]-rest[1],rest[7]-rest[4]
    leg_length = np.linalg.norm(thigh)+np.linalg.norm(shin)
    pole = joints[4]-joints[1]

    def aim_ankle(target):
        hip,knee = _leg_frames(joints[1],target,pole,thigh,shin)
        ankle = (hip@knee).T @ world_foot
        return Rotation.from_matrix(axes.T @ np.array([base[0].T@hip,knee,ankle]) @ axes).as_rotvec()

    # Evaluate small forward changes first. This is an analytical proposal inside
    # one start; only the selected pose is sent to full independent acceptance.
    targets = joints[7]+leg_length*np.linspace(.05,.275,19)[:,None]*_FORWARD
    trial = np.broadcast_to(q,(len(targets),55,3)).copy()
    trial[:,[1,4,7]] = np.array([aim_ankle(p) for p in targets])
    t_batch = np.broadcast_to(t,(len(targets),3))
    vertices,_ = skin.evaluate(trial,t_batch)
    target_z = .0004
    targets[:,2] += np.clip(target_z-vertices[:,sole_slots["left_sole"],2].min(axis=1),-.002,.006)
    trial[:,[1,4,7]] = np.array([aim_ankle(p) for p in targets])
    vertices,_ = skin.evaluate(trial,t_batch)
    for i, candidate in enumerate(vertices):
        if any(candidate[slots,2].min() < -SURFACE_EPS_M or
               np.count_nonzero(candidate[slots,2]<=.010)<max(min(3,len(slots)),np.ceil(.15*len(slots)))
               for slots in sole_slots.values()):
            continue
        # Pose correctives can move the seat patch even with an identical root.
        if any(contact_measurement(candidate,cad,c)["status"]!="pass" for c in sparse_contacts):
            continue
        crossing = [_crossing(*pair)[0] for pair in candidate[triangle_slots]]
        if all(not value["exact_transverse_crossing"] or
               (value["max_footprint_negative_extent_mm"] is not None and
                value["max_footprint_negative_extent_mm"]<=_MAX_NORMAL_EXCURSION_MM and
                value["exact_cross_segment_mm"]<=_MAX_SEGMENT_MM) for value in crossing):
            return trial[i],float(np.linalg.norm(targets[i,:2]-joints[7,:2]))
    return None
