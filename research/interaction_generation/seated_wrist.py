"""Torso-local soft targets for unbound wrists in a seated armrest corridor."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from .fold_diagnostics import _crossing
from .hand_seed import _between, _world_rotations, solve_two_bone
from .pose_priors import body_axes
from .solver_core import SparseSkin
from .toe_intrinsic import _MAX_NORMAL_EXCURSION_MM


_SIDE_NAMES = ("left","right")
_RAILS = ("left_armrest","right_armrest")
_INNER_CLEARANCE_M = .025


def free_seated_sides(contacts, regions):
    """Activate only with seated support and an explicitly mapped armrest pair."""
    if (not all(region in regions for region in _RAILS) or
            not any(c["body_part"]=="pelvis" and c["role"]=="support" for c in contacts)):
        return ()
    bound = {c["body_part"] for c in contacts if c["role"] in {"touch","support","clearance"}}
    return tuple(i for i,name in enumerate(_SIDE_NAMES)
                 if not {f"{name}_palm",f"{name}_elbow"} & bound)


def wrist_local_zone(thigh_point,side):
    """Return the box beside the mid-thigh in (right, forward, up) torso metres."""
    outward = [(-.130,-.040),(.040,.130)][side]
    low = np.asarray(thigh_point)+[outward[0],.060,.070]
    high = np.asarray(thigh_point)+[outward[1],.245,.205]
    return low,high


def _torso_frame(joints):
    frame = np.stack([axis[0] for axis in body_axes(joints[None])])
    thighs = ((joints[[1,2]]+joints[[4,5]])*.5-joints[0]) @ frame.T
    return joints[0],frame,thighs


def _rail_corridor(cad):
    regions = cad.regions
    left,right = [cad.triangles[list(regions[key])].reshape(-1,3) for key in _RAILS]
    crosswise = right.mean(axis=0)-left.mean(axis=0)
    crosswise[2] = 0.
    width = np.linalg.norm(crosswise)
    if width<1e-8:
        return None
    axis = crosswise/width
    rails = (left@axis,right@axis)
    inner = np.array([rails[0].max(),rails[1].min()])
    outer = np.array([rails[0].min(),rails[1].max()])
    if inner[1]-inner[0] <= 2*_INNER_CLEARANCE_M:
        return None
    return axis,inner,outer


def wrist_receipt(joints,cad,sides):
    """Report actual target residuals and signed distances to CAD rail edges."""
    corridor = _rail_corridor(cad)
    if corridor is None:
        return {}
    root,frame,thighs = _torso_frame(joints)
    axis,inner,outer = corridor
    inside_sign = np.array([1.,-1.])
    records = {}
    for side in sides:
        low,high = wrist_local_zone(thighs[side],side)
        wrist = joints[20+side]
        local = (wrist-root) @ frame.T
        residual = local-np.clip(local,low,high)
        projection = float(wrist@axis)
        clear_inner = inside_sign*(projection-inner)
        clear_outer = inside_sign*(projection-outer)
        records[_SIDE_NAMES[side]] = dict(
            torso_wrist_mm=(local*1000).tolist(),
            torso_target_low_mm=(low*1000).tolist(),
            torso_target_high_mm=(high*1000).tolist(),
            distance_to_target_mm=float(np.linalg.norm(residual)*1000),
            inner_edge_clearance_mm=float(clear_inner[side]*1000),
            outer_edge_clearance_mm=float(clear_outer[side]*1000),
            nearest_rail_region_mm=float(cad.nearest(wrist[None],_RAILS[side]).distance_m[0]*1000),
            target_met=bool(np.linalg.norm(residual)<=.003 and clear_inner.min()>=_INNER_CLEARANCE_M))
    return records


def _arm_seed(body,q,joints,cad,sides):
    """Aim the forearms inward while leaving room between each elbow and the ribs."""
    corridor = _rail_corridor(cad)
    if corridor is None:
        return None
    axis,inner,_ = corridor
    root,frame,thighs = _torso_frame(joints)
    x,y,z = frame
    world = _world_rotations(body,q)
    rest = body.rest_joints.numpy()
    result = q.copy()
    for side in sides:
        sign = (-1.,1.)[side]
        shoulder,elbow,wrist = 16+side,18+side,20+side
        upper,lower = rest[elbow]-rest[shoulder],rest[wrist]-rest[elbow]
        low,high = wrist_local_zone(thighs[side],side)
        goal = np.clip(thighs[side]+[sign*.045,.110,.205],low,high)
        target = root+goal@frame
        lateral = float(target@axis)
        target += (np.clip(lateral,inner[0]+_INNER_CLEARANCE_M,inner[1]-_INNER_CLEARANCE_M)-lateral)*axis
        # The two native shoulders need different axial roll to keep SMPL-X
        # upper-arm skin clear as the forearm turns in towards the thigh.
        forward_pole,roll_deg = ((-.20,50.),(.50,-75.))[side]
        pole = forward_pole*y+sign*3.*x-z
        target_elbow,target_wrist = solve_two_bone(
            joints[shoulder],target,np.linalg.norm(upper),np.linalg.norm(lower),pole,
            flex_bounds_deg=(22.,95.))
        upper_goal = target_elbow-joints[shoulder]
        lower_goal = target_wrist-target_elbow
        arm = _between(world[shoulder]@upper,upper_goal)@world[shoulder]
        axis_roll = np.deg2rad(roll_deg)*upper_goal/np.linalg.norm(upper_goal)
        arm = Rotation.from_rotvec(axis_roll).as_matrix()@arm
        forearm = _between(world[elbow]@lower,lower_goal)@world[elbow]
        parent = world[body.parents[shoulder-1]]
        result[[shoulder,elbow]] = Rotation.from_matrix([parent.T@arm,arm.T@forearm]).as_rotvec()
    return result


def _preserve_toe_seam(body,q,t,sides,pairs):
    """Select comfortable wrist orientation without driving an existing toe seam deeper."""
    if not pairs:
        return q
    faces = body.faces[np.asarray(pairs)]
    ids = np.unique(faces)
    slots = np.searchsorted(ids,faces)
    skin = SparseSkin(body,ids)
    wrists = [20+i for i in sides]
    trial = q.copy()

    def residual(delta):
        trial[wrists] = q[wrists]+delta.reshape(-1,3)
        vertices,_ = skin.evaluate(trial[None],t[None])
        depth = [_crossing(*pair)[0]["max_footprint_negative_extent_mm"] or 0.
                 for pair in vertices[0,slots]]
        # Keep a small margin to the existing independent classification limit.
        return np.r_[np.maximum(np.asarray(depth)-(_MAX_NORMAL_EXCURSION_MM-.020),0.),.02*delta]

    fit = least_squares(residual,np.zeros(3*len(sides)),bounds=(-.33,.33),
                        jac="3-point",diff_step=.02,max_nfev=22)
    trial[wrists] = q[wrists]+fit.x.reshape(-1,3)
    return trial


def refine_seated_wrists(body,verifier,cad,q,t,contacts,initial_report):
    """Attempt one bounded arm-only initialization and independently verify it."""
    sides = free_seated_sides(contacts,cad.regions)
    if not sides:
        return q,initial_report,None,0
    with torch.inference_mode():
        _, joints = body(torch.from_numpy(q),torch.from_numpy(t),mesh=False)
    before = wrist_receipt(joints.numpy(),cad,sides)
    if not before or all(r["target_met"] for r in before.values()):
        return q,initial_report,None,0
    trial = _arm_seed(body,q,joints.numpy(),cad,sides)
    if trial is None:
        return q,initial_report,None,0
    toes = initial_report["self_intersection"].get("intrinsic_toe_pairs",[])
    trial = _preserve_toe_seam(body,trial,t,sides,toes)
    with torch.inference_mode():
        _, wrist_joints = body(torch.from_numpy(trial),torch.from_numpy(t),mesh=False)
    after = wrist_receipt(wrist_joints.numpy(),cad,sides)
    candidate_geometry = None
    if after and all(r["target_met"] for r in after.values()):
        candidate_geometry = verifier.evaluate(trial,t,cad,contacts,repair_witnesses=False)
    adopted = candidate_geometry is not None and candidate_geometry["status"]=="pass"
    extension = dict(adopted=adopted,before=before,after=after if adopted else before)
    return (trial if adopted else q,candidate_geometry if adopted else initial_report,extension,
            int(candidate_geometry is not None))
