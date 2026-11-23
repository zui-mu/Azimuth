"""Deterministic support candidates with an exact furniture and floor gate."""
import torch

from foot_model import previous
from support_solver import fit_support

STARTS = ((0.,0.,0.),(0.,.003,.012),(0.,.006,-.010))


def canonical(pose,translation):
    # A float32 batch reduction can move a local optimizer across a contact cusp.
    return (pose*5000.).round()/5000.,(translation*10000.).round()/10000.


def previous_targets(check,contact):
    feet = previous.foot_heights(check)
    relative = feet-feet.min()
    planted = relative<8.
    support = ()
    if contact is not None:
        probability = contact.sigmoid()
        votes = probability[2:]>=.65
        if votes.any():
            planted = votes
        if probability[:2].max().item()>=.68:
            support = (('left','right')[int(probability[:2].argmax())],)
    return torch.where(planted,torch.full_like(feet,.8),relative.clamp(9.,65.)),support


def fit(runtime,pose,translation,tokens,asset,contact=None,height=None):
    q,t = canonical(pose,translation)
    before,joints = runtime.measurement(q,t,asset)
    nominal,support = previous_targets(before,contact)
    target = ((nominal if height is None else height)*5.).round()/5.
    obs = previous.image_evidence(tokens[:,:previous.RGB_DIM],joints)
    old_px = previous.image_scores(obs,joints)[1].item()
    current = previous.foot_heights(before)

    def valid_contact(check):
        gap = previous.seat_gap(check)
        heights = previous.foot_heights(check)
        return (gap is not None and -.1<=gap<=5.
            and bool(torch.equal(heights>8.,target>8.)) and (heights-target).abs().max().item()<=6.)

    chosen = (q,t,before,'unchanged' if previous.clear(before) and valid_contact(before) else 'unresolved',0.,old_px)
    chosen_score = float('inf')
    if chosen[3]!='unchanged':
        mesh = runtime.constraints(asset)
        for index,offset in enumerate(STARTS):
            start = t + t.new_tensor(offset)
            fitted,trans = fit_support(mesh,q,start,(target/1000.).tolist(),seated_sides=support,
                                      image_loss=lambda j:previous.image_scores(obs,j)[0],max_updates=52)
            measured,fitted_joints = runtime.measurement(fitted,trans,asset)
            if not previous.clear(measured) or not valid_contact(measured):
                continue
            drift = (fitted_joints[:22]-joints[:22]).norm(dim=-1).mean().item()*1000.
            px = previous.image_scores(obs,fitted_joints)[1].item()
            if drift>35. or px>old_px+4.:
                continue
            height_error = (previous.foot_heights(measured)-target).abs().mean().item()
            score = drift/8.+height_error/2.+max(px-old_px,0.)/2.
            if score<chosen_score:
                chosen_score = score
                chosen = fitted,trans,measured,f'start_{index+1}',drift,px
            if height_error<=2. and (previous.foot_heights(measured)-target).abs().max().item()<=3.5:
                break
    p,position,final,method,drift,px = chosen
    gap = previous.seat_gap(final)
    return p,position,dict(initial=before,final=final,method=method,
        collision_free=previous.clear(final),seat_supported=gap is not None and -.1<=gap<=5.,
        target_height_mm=target.tolist(),joint_drift_mm=drift,prior_height_mm=current.tolist(),
        target_contact_reached=valid_contact(final),image_change_px=px-old_px)
