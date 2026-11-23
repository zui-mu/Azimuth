"""Separate bar collisions from floor/seat and audit matched pose changes."""
import torch

from bar_data import matched
from bar_model import FOOT
from contact_model import INPUT_WIDTH
from direct_model import decode
from train_local import score_fields
import train_direct as core


class MeasurementLedger:
    def __init__(self,runtime):
        self.runtime=runtime
        self.bar=[]

    def __getattr__(self,name):
        return getattr(self.runtime,name)

    def measurement(self,pose,translation,asset):
        checks,joints=self.runtime.measurement(pose,translation,asset)
        part="geometry_crossbar"
        contact=(checks["intersecting_triangles_by_component"].get(part,0)>0
                 or checks["sampled_penetration_mm_by_component"].get(part,0.)>.1
                 or part in checks["components_enclosed_by_human_mesh"])
        self.bar.append(contact)
        return checks,joints


def physical(row):
    return row["collision_free"] and row["seat_supported"]


def joint_ok(row):
    if not (row["complete"] and row["planted"]):
        return False
    action=row["action"]
    if action not in ("left","right"):
        return True
    elevation=row["metrics"]["feet_mm"]
    i=int(action=="right")
    return elevation[i]-elevation[1-i]>=8.


@torch.no_grad()
def measure(runtime,model,norm,data,counterfactual=False):
    wrapped=MeasurementLedger(runtime)
    scores=score_fields(wrapped,model,norm,data)
    rows=scores["cases"]
    for row,bar in zip(rows,wrapped.bar,strict=True):
        row["crossbar_collision"]=bar
    predicted=torch.tensor([r["joints"] for r in rows])[:,FOOT]
    truth=data.joints[:,FOOT]
    pairs=matched(data)
    outcomes={}
    for kind,cohort in pairs.items():
        a,b=cohort.unbind(dim=1)
        movement=predicted[b]-predicted[a]
        target=truth[b]-truth[a]
        detected=target.flatten(1).norm(dim=1)>1e-5
        outcome=dict(pairs=len(a), both_physical=sum(physical(rows[x]) and physical(rows[y]) for x,y in cohort.tolist()),
                both_joint=sum(joint_ok(rows[x]) and joint_ok(rows[y]) for x,y in cohort.tolist()),
                b_bar=sum(rows[y]["crossbar_collision"] for y in b.tolist()),
                relative_error_mm=float((movement-target).norm(dim=-1).mean()*1000),
                target_mm=float(target.norm(dim=-1).mean()*1000),
                predicted_mm=float(movement.norm(dim=-1).mean()*1000),
                direction_matches=int(((movement*target).sum((1,2))>0).sum()))
        if counterfactual:
            tokens=torch.cat((data.tokens[a,:,:INPUT_WIDTH],data.tokens[b,:,INPUT_WIDTH:]),dim=2)
            q,t,_=decode(model,tokens,norm)
            altered=core.fk(runtime.body,q,t)[:,FOOT]-predicted[a]
            outcome["geometry_swap_mm"]=float(altered.norm(dim=-1).mean()*1000)
            outcome["geometry_swap_toward"]=int((((altered*target).sum((1,2))>0)&detected).sum())
        outcomes[kind]=outcome
    scores["paired"]=outcomes
    return scores


def ranking(report):
    needed=report["paired"]["conflict"]
    all_scores=report["all"]
    return [-needed["both_joint"],-needed["both_physical"],needed["b_bar"],
            -all_scores["all_requirements"],-report["paired"]["far"]["both_joint"],
            -all_scores["pose"]["action"],needed["relative_error_mm"]]


def summary(report):
    return {key:report[key] for key in ("all","contact","pair_kind","paired")}


def short(report):
    conflict=report["paired"]["conflict"]
    whole=report["all"]
    return dict(pair_joint=conflict["both_joint"],pair_physical=conflict["both_physical"],bar=conflict["b_bar"],
                action=whole["pose"]["action"],physical=whole["pose"]["physical"],joint=whole["all_requirements"],
                paired_mm=round(conflict["relative_error_mm"],2),far_mm=round(report["paired"]["far"]["predicted_mm"],2))

