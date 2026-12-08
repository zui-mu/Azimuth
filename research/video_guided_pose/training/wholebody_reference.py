"""Fit constrained per-pose training targets on public L5 baseline packets."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.functional import smooth_l1_loss

from azimuth.body import MODEL_TO_CHAIR
from ..geometry.wholebody_parts import PART_NAMES, joint_parts, skinned_parts
from ..model.wholebody import LOCAL_RAD, ROOT_RAD, SHIFT_M, bounded_pose, rotation_mask
from ..observations.keypoints import JOINT_IDS
from .wholebody import prepare_target


REF_SETTINGS = dict(iterations=28, evaluations=36, robust_scale_m=.04, skin_weight=.65,
                    support_weight=.22, free_weight=.15, magnitude_weight=.04,
                    min_geometry_gain=1.e-5)


def mean_error(x,y):
    return float((x-y).norm(dim=-1).mean()*1000.) if len(x) else None


def positions(body,q,t,target):
    skin,joints=body(q,t,vertex_indices=target["ids"])
    return skin,joints


def geometry_loss(skin,joints,target):
    terms=[]
    for a,b,w in ((joints[target["joint_ids"]],target["joint_truth"],1.),
                  (skin[target["skin_ids"]],target["skin_truth"],REF_SETTINGS["skin_weight"])):
        if len(a):
            distance=(a-b).norm(dim=-1)
            terms.append(w*smooth_l1_loss(distance/.04,torch.zeros_like(distance)))
    return sum(terms,start=skin.new_zeros(()))


def contact_losses(skin,target):
    support=[smooth_l1_loss(((skin[idx]-closest)*n).sum(-1)/.02,torch.zeros(len(idx)))
             for idx,closest,n in target["positive"]]
    free=[((.025-((skin[idx]-closest)*n).sum(-1)).clamp_min(0.)/.025).square().mean()
          for idx,closest,n in target["free"]]
    return tuple(torch.stack(group).mean() if group else skin.new_zeros(()) for group in (support,free))


def constrain(body,sample,target):
    q0,t0=sample["q"],sample["t"]
    mask=rotation_mask(sample["points"],sample["support"],sample["distal"])
    shift=torch.zeros(3,requires_grad=True)
    angle=torch.zeros((22,3),requires_grad=True)
    opt=torch.optim.LBFGS([shift,angle],lr=.75,max_iter=REF_SETTINGS["iterations"],
                         max_eval=REF_SETTINGS["evaluations"],line_search_fn="strong_wolfe")
    evaluations=0
    frame=q0.new_tensor(MODEL_TO_CHAIR)
    best=None
    with torch.no_grad():
        before=positions(body,q0,t0,target)
        start_geo=float(geometry_loss(*before,target))
        start_contact=contact_losses(before[0],target)
    best_loss=start_geo+REF_SETTINGS["support_weight"]*float(start_contact[0])+REF_SETTINGS["free_weight"]*float(start_contact[1])

    def closure():
        nonlocal evaluations,best,best_loss
        opt.zero_grad()
        q,t,delta=bounded_pose(q0,t0,shift,angle,mask,training=True)
        v,j=positions(body,q,t,target)
        geo=geometry_loss(v,j,target)
        support,free=contact_losses(v,target)
        magnitude=(((t-t0)/SHIFT_M).square().sum()
                   +(delta[0]/ROOT_RAD).square().sum()
                   +(delta[1:]/LOCAL_RAD).square().sum()/mask[1:].sum().clamp_min(1))
        loss=geo+REF_SETTINGS["support_weight"]*support+REF_SETTINGS["free_weight"]*free+REF_SETTINGS["magnitude_weight"]*magnitude
        loss.backward()
        evaluations+=1
        if not all(x is not None and x.isfinite().all() for x in (loss,shift.grad,angle.grad)):
            raise ValueError("Nonfinite bounded reference fit")
        if float(loss.detach()) < best_loss and float(geo.detach()) < start_geo-REF_SETTINGS["min_geometry_gain"]:
            best_loss=float(loss.detach())
            best=(shift.detach().clone(),angle.detach().clone())
        return loss

    if len(target["joint_ids"])+len(target["skin_ids"]):
        opt.step(closure)
    with torch.no_grad():
        raw_root,raw_rot=best if best is not None else (torch.zeros(3),torch.zeros((22,3)))
        q,t,rot=bounded_pose(q0,t0,raw_root,raw_rot,mask)
        v,j=positions(body,q,t,target)
        row=geometry_loss(v,j,target).item()
        if not np.isfinite(row) or row>start_geo+1.e-6:
            raise ValueError("Constrained reference did not replay its registered improvement")
        assert (t-t0).norm()<=SHIFT_M+1.e-6
        assert rot[0].norm()<=ROOT_RAD+1.e-6 and rot[1:].norm(dim=-1).max()<=LOCAL_RAD+1.e-6
        assert torch.equal(q[:22][~mask],q0[:22][~mask]) and torch.equal(q[22:],q0[22:])
        support,free=contact_losses(v,target)
        return dict(q=q,t=t,rotation=rot,shift_m=(t-t0)@frame.T,
                    raw_root=raw_root,raw_rot=raw_rot,vertices=v,joints=j),dict(
            closure_evaluations=evaluations,zero_reference=best is None,geometry_loss_before=start_geo,
            geometry_loss_after=row,support_loss_before=float(start_contact[0]),support_loss_after=float(support),
            free_loss_before=float(start_contact[1]),free_loss_after=float(free)),before


def make_reference(body,mapping,sample,visibility,case,meta,truth,cad,stable_vertices):
    vertex_parts,_=skinned_parts(body)
    ids=stable_vertices[visibility[:,stable_vertices.numpy()].sum(axis=0)>=2]
    confidence_mask=np.asarray(truth["visible"][:3]).any(axis=0)
    joint_ids=torch.tensor(np.asarray(JOINT_IDS)[confidence_mask],dtype=torch.long)
    joint_ids=joint_ids[sample["support"][joint_ids]]
    # Contact anchors come from the original training-only graph. Stable skin
    # points use baseline RGB/CAD visibility and the certified vertex identity.
    base=prepare_target(body,mapping,ids,sample,case,meta,truth,cad)
    target=dict(ids=base["ids"],joint_ids=joint_ids,joint_truth=base["joints"][joint_ids],
                skin_ids=base["surface_indices"],skin_truth=base["vertices"],
                positive=base["positive"],free=base["free"])
    ref,fit,(v0,j0)=constrain(body,sample,target)
    angle=(Rotation.from_rotvec(sample["q"][:22].numpy()).inv()*
           Rotation.from_rotvec(truth["q"][:22])).magnitude()
    supported=rotation_mask(sample["points"],sample["support"],sample["distal"])
    raw_root=float((j0[0]-base["joints"][0]).norm()*1000.)
    per_part={}
    for i,part in enumerate(PART_NAMES):
        jj=joint_parts()[joint_ids.numpy()]==i
        vv=vertex_parts[ids.numpy()]==i
        rr=(joint_parts()[:22]==i)&supported.numpy()
        per_part[part]=dict(observed_joints=int(jj.sum()),stable_skin_points=int(vv.sum()),
            supported_rotations=int(rr.sum()),outside_rotations=int((rr & (angle > np.r_[ROOT_RAD,[LOCAL_RAD]*21])).sum()),
            joint_before_mm=mean_error(j0[joint_ids[jj]],target["joint_truth"][jj]),
            joint_after_mm=mean_error(ref["joints"][joint_ids[jj]],target["joint_truth"][jj]),
            skin_before_mm=mean_error(v0[target["skin_ids"][vv]],target["skin_truth"][vv]),
            skin_after_mm=mean_error(ref["vertices"][target["skin_ids"][vv]],target["skin_truth"][vv]),
            max_reference_rot_deg=float(np.degrees(ref["rotation"][rr].norm(dim=-1).max().item())) if rr.any() else 0.)

    return ref,target,dict(case=case["pose_id"],**fit,parts=per_part,support_groups=len(target["positive"]),
        free_groups=len(target["free"]),rotation_mask=supported.tolist(),
        original_rotation_request_deg=np.degrees(angle).tolist(),reference_rotation_rad=ref["rotation"].tolist(),
        original_pelvis_error_mm=raw_root,reference_root_shift_m=ref["shift_m"].tolist(),
        reroot_flag=bool(raw_root>SHIFT_M*1000 or (supported[0] and angle[0]>ROOT_RAD)),
        position_supervision=int(len(ids)+len(joint_ids)),rotation_supervision=int(supported.sum()))

