"""Audit which sampled cues can see a near crossbar on held-out validation cases."""
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LOCAL = HERE.with_name("local_contact_study")
sys.path.insert(0, str(LOCAL))
from local_data import captures, engine, starts
from assess_local import load_checkpoint
from contact_model import INPUT_WIDTH, local_geometry, with_geometry
from direct_model import decode, digest, read, write
from train_direct import fk
from follow_model import FOOT_JOINTS
from azimuth.collision import triangle_box_hits, TRIANGLE_TOLERANCE_M
from azimuth.geometry import box_signed_distance
from azimuth.training.pose_net import unpack_pose

BAR = "geometry_crossbar"
TOLERANCE_MM = TRIANGLE_TOLERANCE_M * 1000.


def matched_validation(data):
    grouped = {}
    for i, item in enumerate(data.items):
        row = item["row"]
        if row["pair_type"] == "near":
            grouped.setdefault((row["matched_id"], item["look"]), {})[row["variant"]] = i
    return torch.tensor([(values["a"], values["b"]) for values in grouped.values()], dtype=torch.long)


def lower_surface_ids(body):
    points = body.template.numpy()
    weights = body.weights.numpy()
    rest = body.rest_joints.numpy()
    regions = []
    for knee, ankle, foot in ((4, 7, 10), (5, 8, 11)):
        between = (points[:, 1] <= rest[knee, 1] + .015) & (points[:, 1] >= rest[ankle, 1] - .025)
        indices = np.flatnonzero(between & (weights[:, [knee, ankle, foot]].sum(axis=1) > .65))
        # Cover the surface, rather than take neighboring vertices in mesh index order.
        subset = points[indices]
        selected = [int(np.argmax(subset[:,2]))]
        residual = np.linalg.norm(subset - subset[selected[0]], axis=1)
        while len(selected) < 32:
            selected.append(int(residual.argmax()))
            residual = np.minimum(residual, np.linalg.norm(subset - subset[selected[-1]], axis=1))
        regions.append((indices, indices[selected]))
    return regions


def box_results(vertices, joints, anchors, asset, regions, faces):
    boxes = [box for box in asset["collision_boxes"] if box["name"] != "seat"]
    bar = next(box for box in boxes if box["name"] == BAR)
    nearest = np.stack([box_signed_distance(anchors, box) for box in boxes])
    winners = nearest.argmin(axis=0)
    bar_places = np.array([boxes[i]["name"] == BAR for i in winners])
    d = box_signed_distance(anchors, bar)
    knee, ankle = joints[[4, 5]], joints[[7, 8]]
    longitudinal = np.linspace(.05, .95, 9)
    centerline = (knee[:, None] + (ankle-knee)[:, None] * longitudinal[None,:,None]).reshape(-1, 3)
    distances = lambda value: float(box_signed_distance(value, bar).min() * 1000.)
    return dict(hits=triangle_box_hits(vertices[faces], bar["min"], bar["max"]), old_min=float(d.min()*1000.),
                winning_bar_points=int(bar_places.sum()), winning_bar_min=float(d[bar_places].min()*1000.)
                if bar_places.any() else None, centerline_min=distances(centerline),
                shin_64_min=distances(vertices[np.concatenate([keep for _, keep in regions])]),
                shin_dense_min=distances(vertices[np.concatenate([all_ids for all_ids, _ in regions])]),
                full_vertex_min=distances(vertices))


def report(rows):
    collision = [r for r in rows if r["hits"] > 0]
    clear = [r for r in rows if r["hits"] == 0]
    result = dict(examples=len(rows), triangle_collision=len(collision))
    for kind, cohort in (("colliding", collision), ("clear", clear)):
        result[kind] = {}
        for field in ("old_min", "winning_bar_min", "centerline_min", "shin_64_min", "shin_dense_min", "full_vertex_min"):
            evidence = [r[field] for r in cohort if r[field] is not None]
            result[kind][field] = dict(inside=sum(x < -TOLERANCE_MM for x in evidence),
                near_10mm=sum(x < 10. for x in evidence), median_mm=median(evidence) if evidence else None,
                present=len(evidence))
    return result


@torch.no_grad()
def main():
    runtime, source, norm, locator = engine()
    (bare, _, _) = captures(runtime, locator, ((LOCAL,"val"),))[0]
    data = with_geometry(bare)
    a,b = matched_validation(data).unbind(dim=1)
    original = data.tokens[a]
    alternate = torch.cat((original[..., :INPUT_WIDTH], data.tokens[b,...,INPUT_WIDTH:]), dim=-1)
    selection_path = LOCAL/"results/selection.json"
    selection = read(selection_path)
    models = {mode: load_checkpoint(source,runtime,norm,starts(),LOCAL,selection["modes"][mode]["representative"])
              for mode in ("B","D")}
    body = runtime.body
    faces = np.asarray(body.faces)
    regions = lower_surface_ids(body)
    ref_anchors = models["B"].anchor_points(data.q[a],data.t[a])
    result = dict(selection_sha256=digest(selection_path), split="val", pairs=len(a),
                  independent_matched_poses=len({data.items[i]["row"]["matched_id"] for i in a}),
                  tested_shin_vertices=[len(x) for x,_ in regions], reference=[], models={})
    for i, ia, ib, anchors in zip(range(len(a)),a,b,ref_anchors,strict=True):
        asset = data.assets[data.items[ib]["row"]["furniture"]]
        vertices,joints = body(data.q[ia],data.t[ia])
        row = box_results(vertices.numpy(), joints.numpy(), anchors.numpy(), asset, regions, faces)
        assert bool(row["hits"]) == data.items[ia]["row"]["paired_geometry_crossbar_collision"]
        result["reference"].append(row)
    print("reference",report(result["reference"]),flush=True)
    for mode, model in models.items():
        raw, features, _ = model.evidence(original)
        other_raw, other_features, _ = model.evidence(alternate)
        torch.testing.assert_close(raw,other_raw,rtol=0.,atol=0.)
        q,t=unpack_pose(raw*norm["scale"]+norm["mean"],norm["fixed"])
        coarse_anchors = model.anchor_points(q,t)
        q1,t1,_ = decode(model,original,norm)
        q2,t2,_ = decode(model,alternate,norm)
        joints_before = fk(body,q1,t1)[:,FOOT_JOINTS]
        joints_after = fk(body,q2,t2)[:,FOOT_JOINTS]
        ref_delta = data.joints[b][:,FOOT_JOINTS]-data.joints[a][:,FOOT_JOINTS]
        pose_delta = joints_after-joints_before
        items=[]
        for index, (ia,ib,pose,translation,anchors) in enumerate(zip(a,b,q,t,coarse_anchors,strict=True)):
            item=data.items[ia]
            asset=data.assets[data.items[ib]["row"]["furniture"]]
            vertices, joints = body(pose,translation)
            row=box_results(vertices.numpy(),joints.numpy(),anchors.numpy(),asset,regions,faces)
            orig_v, _ = body(q1[index],t1[index])
            swap_v, _ = body(q2[index],t2[index])
            crossbar=next(part for part in asset["collision_boxes"] if part["name"]==BAR)
            def hits(v):
                return triangle_box_hits(v.numpy()[faces],crossbar["min"],crossbar["max"])
            row.update(id=item["row"]["id"], look=item["look"], orig_output_hits_under_b=hits(orig_v),
                       swapped_output_hits_under_b=hits(swap_v),
                       geometric_input_change_l2=float((features[index,-80:]-other_features[index,-80:]).norm()),
                       feet_motion_mm=float(pose_delta[index].norm(dim=-1).mean()*1000.),
                       feet_ref_motion_mm=float(ref_delta[index].norm(dim=-1).mean()*1000.),
                       feet_motion_projection_mm=float(((pose_delta[index]*ref_delta[index]).sum()/
                                                        ref_delta[index].norm().clamp_min(1e-9))*1000.))
            items.append(row)
        summary=report(items)
        summary.update(reference_motion_mm=mean(r["feet_ref_motion_mm"] for r in items),
                       motion_mm=mean(r["feet_motion_mm"] for r in items),
                       projected_motion_mm=mean(r["feet_motion_projection_mm"] for r in items),
                       paired_feature_change=sum(r["geometric_input_change_l2"]>1e-5 for r in items),
                       before=sum(r["orig_output_hits_under_b"]>0 for r in items),
                       after=sum(r["swapped_output_hits_under_b"]>0 for r in items))
        result["models"][mode]=dict(seed=selection["modes"][mode]["representative"]["seed"],
                                    step=selection["modes"][mode]["representative"]["step"],
                                    summary=summary,rows=items)
        print(mode,summary,flush=True)
    result["reference_summary"]=report(result["reference"])
    write(HERE/"audit.json",result)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    main()
