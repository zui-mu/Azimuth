"""Direct development scoring after prediction. The guard retains old frozen rows."""
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from training.evaluation import regression_dev as scoring
from training.losses.target_decoder_loss import input_batch, FROZEN, training_loss

SIDES = ("left", "right")


def protect(args, result):
    q, trace = result
    if not torch.equal(args[0][:, FROZEN], q[:, FROZEN]) or not torch.equal(args[1], trace["translation"]):
        raise ValueError("Decoder changed protected pose or translation")
    for side in range(2):
        keep = ~trace["active"][:, side]
        if not torch.equal(args[0][keep,16+side:22:2], q[keep,16+side:22:2]):
            raise ValueError("Inactive arm changed")
    for x in (q, trace["provisional_pose"], trace["goal"], trace["elbow"], trace["wrist_frame"],
              trace["swivel"], trace["rail_avoidance"], trace["raw_targets"]):
        if not bool(torch.isfinite(x).all()):
            raise ValueError("Nonfinite geometry")


def score(entry, ctx, res, v, j):
    item = entry["item"]
    row, gt = item["row"], item["reference_joints"].numpy()
    sample = SimpleNamespace(name=row.id, family=row.family, lift_side=row.lift_side,
                             rail_contact=row.rail_contact)
    raw = scoring.strict_score(sample,v,j,res.body,ctx.hand_measure,ctx.regions,ctx.body_faces,
                               res.assets[row.furniture],gt)
    hands = {side:bool(raw["hands"][side]["rail" if r else "thigh" if t else "free"])
             for side,r,t in zip(SIDES,row.rail_contact,row.thigh_contact,strict=True)}
    action = scoring.action_pass(j,gt)
    geom = raw["geometry"]
    components = geom["intersecting_triangles_by_component"]
    clear = (not any(components.values()) and not geom["components_enclosed_by_human_mesh"]
             and geom["maximum_sampled_penetration_mm"] <= .1 and geom["ground_penetration_mm"] <= .1)
    return dict(uid=row.uid, hand_state=row.hand_state, hand_side=row.hand_side, furniture=row.furniture,
                strict=bool(action and all(hands.values()) and raw["gates"]["joint_success"]),
                action=action, hand_pass=hands, hands=all(hands.values()), score=raw,
                collision_free=bool(clear), body_clear=raw["gates"]["body_clear"],
                feet_correct=raw["gates"]["feet_correct"],
                armrest_intersections=any(n and "armrest" in k for k,n in components.items()),
                forearm_torso=any("forearm/torso" in k for k in raw["body_intersection_counts"]),
                error_mm=(np.linalg.norm(j[:22]-gt[:22],axis=-1)*1000).tolist())


def groups(rows):
    if len({x["uid"] for x in rows}) != 48 or len(rows)!=48:
        raise ValueError("Invalid development roster")
    out = {}
    for k in ("all","rail","thigh","hover"):
        part = [r for r in rows if k=="all" or r["hand_state"]==k]
        if len(part) != (48 if k=="all" else 16):
            raise ValueError("Incomplete hand group")
        out[k] = dict(n=len(part), **{field:sum(bool(r[field]) for r in part)
                      for field in ("strict","hands","action","feet_correct","body_clear",
                                    "armrest_intersections","forearm_torso","collision_free")})
    return out


def lower_guard(rows, frozen):
    prior, ref = frozen["baseline"], frozen["contract"]
    new = {r["uid"]:r for r in prior["new_validation"]["rows"]}
    updated, lost_floor, lost_seat = [], [], []
    for row in rows:
        uid, raw = row["uid"], row["score"]
        base = new[uid]
        g = raw["geometry"]
        gaps = [v for v in g["seat_gap_mm"].values() if v is not None]
        seat = bool(gaps and -.1 <= min(gaps) <= 5.)
        if base["seat"] and not seat:
            lost_seat.append(uid)
        if base["floor_penetration_mm"] <= .1 < g["ground_penetration_mm"]:
            lost_floor.append(uid)
        updated.append(dict(base, special=raw, strict_joint=row["strict"], joints_mm=raw["mpjpe_mm"],
                            floor_penetration_mm=g["ground_penetration_mm"], seat=seat,
                            physical=raw["gates"]["collision_and_seat"]))
    result = scoring.guard(dict(prior,new_validation=dict(rows=updated)),ref)
    result["checks"].update(floor_case_preserved=not lost_floor,seat_case_preserved=not lost_seat)
    result.update(passed=all(result["checks"].values()),lost_floor=lost_floor,lost_seat=lost_seat,
                  old_model_replayed=False)
    return result


def decision(summary, lower, avoidance, first, cuts, maximum):
    total, rail, thigh = (summary[k] for k in ("all","rail","thigh"))
    checks = dict(strict=total["strict"]>=cuts["strict"],rail_strict=rail["strict"]>=cuts["rail_strict"],
                  rail_collision=rail["armrest_intersections"]<=cuts["rail_collision_max"],
                  thigh_strict=thigh["strict"]>=cuts["thigh_strict"],
                  thigh_body_clear=thigh["body_clear"]>=cuts["thigh_body_clear"],
                  hover_hands=summary["hover"]["hands"]>=cuts["hover_hands"],
                  forearm=total["forearm_torso"]<=cuts["forearm_torso_max"], lower=lower["passed"],
                  rail_avoidance=median(avoidance)<=cuts["rail_avoidance_median_max_mm"]
                                 and max(avoidance)<=maximum+.00001,
                  rail_first_raise=median(first)<=cuts["rail_first_raise_median_max_mm"])
    return dict(gates=checks, passed=all(checks.values()), rank=[
        total["strict"],rail["strict"],thigh["strict"],-rail["armrest_intersections"],thigh["body_clear"]])


def choose(history, allow_last=False):
    from azimuth.prediction.unified.runtime import selectable_step
    return max((x for x in history if x["passed"] is True and selectable_step(x["step"], allow_last)), key=lambda x:(x["rank"],-x["step"]), default=None)


@torch.no_grad()
def evaluate(res, entries, frozen, gate=False):
    model = res.decoder.eval()
    ctx = scoring.make_context(res.body,res.regions)
    rows, avoidance, first = [], [], []
    features = []
    hook = model.mapping.register_forward_pre_hook(lambda _, args: features.append(args[0][0].tolist()))
    try:
        for e in entries:
            r = e["item"]["row"]
            args = input_batch([e],e["state_gate"][None] if gate else None)
            q,tr = model(*args,res.meshes[r.furniture])
            protect(args,(q,tr))
            v,j = res.body(q[0],args[1][0])
            if not (v.isfinite().all() and j.isfinite().all()):
                raise ValueError("Nonfinite forward")
            item = score(e,ctx,res,v.numpy(),j.numpy())
            _,frames = model.frames(q,args[1])
            _,truth = model.frames(e["item"]["pose"][None],e["item"]["translation"][None])
            rot = frames[0,18:22] @ truth[0,18:22].transpose(-1,-2)
            err = ((rot.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1).acos().rad2deg()
            item.update(state=args[3][0].tolist(), features=features[-1], rotation_deg=err.tolist(),
                        observed=e["measured"].tolist(),quality=e["quality"].tolist(),
                        trace={k:tr[k][0].tolist() for k in ("raw_targets","anchor","goal","supported_goal",
                            "wrist_frame","swivel","first_raise","rail_avoidance","reached","elbow",
                            "thigh_z_raise","active","provisional_pose","final_pose")})
            rows.append(item)
            if r.hand_state=="rail":
                side = SIDES.index(r.hand_side)
                avoidance.append(float(1000*tr["rail_avoidance"][0,side].norm()))
                first.append(float(1000*tr["first_raise"][0,side]))
    finally:
        hook.remove()
    grouped,lower = groups(rows),lower_guard(rows,frozen)
    report = dict(summary=grouped,rows=rows,lower=lower,rail_max=max(avoidance),
                  rail_median=median(avoidance),first_median=median(first),known_categories=not gate)
    if not gate:
        report.update(decision(grouped,lower,avoidance,first,frozen["teacher"],frozen["maximum"]))
        # Equal-sized furniture batches, every development row once. No jitter.
        parts = []
        for key in sorted({e["item"]["row"].furniture for e in entries}):
            batch = [e for e in entries if e["item"]["row"].furniture==key]
            loss,terms = training_loss(model,res,batch)
            parts.append(dict(total=float(loss),**{k:float(v) for k,v in terms.items()}))
        report["dev_loss"] = {k:sum(p[k] for p in parts)/len(parts) for k in parts[0]}
    return report
