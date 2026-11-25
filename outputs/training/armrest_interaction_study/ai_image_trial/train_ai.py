"""Adapt the armrest pilot to annotated AI RGB triplets and score whole held-out triplets."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_pilot as pilot
from armrest_reference import measure_palms, palm_regions
from azimuth.body import JOINT_INDEX
from azimuth.training.pose_net import unpack_pose

STEPS = 40
SEED = 343711
OUTPUT = HERE / "results"
PILOT_RESULTS = HERE.parent / "results/pilot"
SPLITS = {"train_low": "train", "train_reach": "train", "test_high": "holdout"}


def read_network():
    runtime, prior, normal, old_hash = pilot.source()
    path = PILOT_RESULTS / "weights.pt"
    if pilot.digest(path) != pilot.read(PILOT_RESULTS / "evaluation.json")["checkpoint_sha256"]:
        raise ValueError("Prior checkpoint changed")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["prior_sha256"] != old_hash:
        raise ValueError("Different frozen image encoder")
    state = ckpt["state"]
    # Shape only. Loading the state restores the pilot normalization as well.
    net = pilot.ArmrestPilot(state["center"].repeat(2, 1))
    net.load_state_dict(state)
    return runtime, prior, normal, net


def init_case(runtime, prior, normal, row):
    case = HERE / "cases" / row["id"] / "views"
    registration = pilot.read(case / "registration.json")
    asset = pilot.feet.geometry(HERE.parent / "furniture" / row["furniture"])
    cameras = sorted(pilot.read(case / "cameras.json"), key=lambda c: c["id"])
    if len(cameras) != 3:
        raise ValueError("Expected a triplet")
    coords = pilot.feet.local_cameras(cameras, registration["world_from_furniture"])
    with torch.no_grad():
        tokens = pilot.read_images(runtime, case, asset)
        features, initial = pilot.observations(prior, normal, tokens[None], pilot.geometry_features(asset)[None])
    r, t, k = [torch.tensor(np.array([c[key] for c in coords]), dtype=torch.float32)
               for key in ("R", "t", "K")]
    marks = []
    hashes = []
    for i, c in enumerate(cameras):
        path = case / c["image"]
        hashes.append(pilot.digest(path))
        with Image.open(path) as im:
            if im.size != (c["width"], c["height"]):
                raise ValueError(f"Incorrect RGB dimensions for {path}")
        for name, xy in row.get("points", {}).get(c["id"], {}).items():
            if name not in JOINT_INDEX or len(xy) != 2 or not (0 <= xy[0] < c["width"] and 0 <= xy[1] < c["height"]):
                raise ValueError(f"Bad landmark {c['id']}, {name}, {xy}")
            marks.append((i, JOINT_INDEX[name], xy))
    unknown_cameras = set(row.get("points", {})) - {c["id"] for c in cameras}
    if unknown_cameras:
        raise ValueError(f"Unknown annotated views: {unknown_cameras}")
    contacts = [row["contact"].get(s) for s in pilot.SIDES]
    if any(x not in (True, False, None) for x in contacts) or len(set(hashes)) != 3:
        raise ValueError("Bad contact flags or duplicate views")
    return dict(row=row, case=case, asset=asset, cameras=cameras, hashes=hashes, features=features,
                initial=initial, r=r, t=t, k=k, marks=marks, contacts=contacts,
                mesh=runtime.constraints(asset))


def project(joints, item):
    cam_xyz = joints[None] @ item["r"].transpose(-2,-1) + item["t"][:,None,:]
    uvz = cam_xyz @ item["k"].transpose(-2,-1)
    return uvz[..., :2] / uvz[..., 2:].clamp_min(.01)


def annotated_error(proj, marks):
    indices = torch.tensor([(v, j) for v, j, p in marks], dtype=torch.long)
    points = torch.tensor([p for v, j, p in marks], dtype=proj.dtype)
    return proj[indices[:,0], indices[:,1]] - points


def weak_loss(model, item, palm_model, fixed):
    packed, logits = model(item["features"], item["initial"])
    q, t = unpack_pose(packed, fixed)
    palm, joints = palm_model(q, t)
    terms = []
    if item["marks"]:
        err = annotated_error(project(joints[0], item), item["marks"])
        terms.append(F.smooth_l1_loss(err / 16., torch.zeros_like(err)))
    for idx, annotation in enumerate(item["contacts"]):
        if annotation is None:
            continue
        target = torch.full_like(logits[:,idx], float(annotation))
        terms.append(.15 * F.binary_cross_entropy_with_logits(logits[:,idx], target))
        if annotation:
            top = item["asset"]["armrests"][pilot.SIDES[idx]]
            patch = palm[0,idx]
            low, high = [patch.new_tensor([top["x"][i], top["y"][i]]) for i in (0,1)]
            miss_xy = (low - patch[:,:2]).relu() + (patch[:,:2] - high).relu()
            # The horizontal target may be anywhere on the top face.
            terms.append(F.smooth_l1_loss(miss_xy/.025, torch.zeros_like(miss_xy)))
            terms.append(F.smooth_l1_loss((patch[:,2]-top["z"]-.003)/.025, torch.zeros_like(patch[:,2])))
            n = F.normalize(torch.linalg.cross(patch[1]-patch[0],patch[2]-patch[0]), dim=0)
            down = n[2] if idx == 0 else -n[2]
            terms.append(.10 * (.5 - down).relu())
    mesh = item["mesh"]
    v = mesh.vertices(q,t)
    low, high = mesh.chair_boxes.unbind(1)
    depth = torch.minimum(v[:,:,None,:]-low, high-v[:,:,None,:]).amin(-1).amax(1)
    terms.append(.10 * ((depth-.0001).relu()/.025).square().sum())
    terms.append(.15 * ((mesh.floor_z-v[...,2].amin()-.0001).relu()/.025).square())
    if item["row"].get("seated", True):
        for side in pilot.SIDES:
            points = v[0,getattr(mesh, f"{side}_seat")]
            outside = (mesh.seat_low-points[:,:2]).relu() + (points[:,:2]-mesh.seat_high).relu()
            z = points[:,2] - mesh.seat_z - .001
            terms.append(.10 * (outside.square().sum(1)+z.square()).amin() / .025**2)
    return sum(terms)


def angle_evidence(proj, item):
    by_view = {(v,j):np.array(xy) for v,j,xy in item["marks"]}
    angles = []
    for view in range(3):
        for side in pilot.SIDES:
            for start, end in (("shoulder","elbow"),("elbow","wrist")):
                a, b = [JOINT_INDEX[f"{side}_{name}"] for name in (start,end)]
                if (view,a) not in by_view or (view,b) not in by_view:
                    continue
                gold = by_view[view,b]-by_view[view,a]
                pred = proj[view,b]-proj[view,a]
                if np.linalg.norm(gold) < 16.:
                    continue
                cosine = np.dot(gold,pred) / max(np.linalg.norm(gold)*np.linalg.norm(pred),1e-9)
                angles.append(math.degrees(math.acos(np.clip(cosine,-1.,1.))))
    return angles


@torch.no_grad()
def evaluate(model, item, runtime, normal, regions, stage):
    packed, logits = model(item["features"], item["initial"])
    q, t = unpack_pose(packed,normal["fixed"])
    v, j = runtime.body(q[0],t[0])
    geometry, _ = runtime.measurement(q[0],t[0],item["asset"])
    palms = measure_palms(v.numpy(),item["asset"],regions)
    proj = project(j,item)
    px = annotated_error(proj, item["marks"]).norm(dim=1).tolist() if item["marks"] else []
    angles = angle_evidence(proj.numpy(),item)
    reprojection = float(np.mean(px)) if px else None
    direction = float(np.median(angles)) if angles else None
    view_errors = {}
    for view, cam in enumerate(item["cameras"]):
        values = [e for e,(v,_,_) in zip(px,item["marks"],strict=True) if view == v]
        view_errors[cam["id"]] = dict(labeled_points=len(values), mean_px=float(np.mean(values)) if values else None)
    evidence_views = len({m[0] for m in item["marks"]})
    action_ok = (reprojection <= 32. and direction <= 35.) if (
        reprojection is not None and direction is not None and evidence_views >= 2) else None
    check_contacts = [palms[side]["contact"] == observed for side, observed in zip(pilot.SIDES,item["contacts"])
                      if observed is not None]
    contact_ok = all(check_contacts) if check_contacts else None
    gap = pilot.BASE.seat_gap(geometry)
    seat_ok = (gap is not None and -.1 <= gap <= 5.) if item["row"].get("seated",True) else None
    collision_ok = bool(pilot.BASE.clear(geometry))
    check = dict(id=item["row"]["id"],split=item["row"]["split"],action=item["row"]["action"],
                 landmarks=len(px),views_annotated=evidence_views,limb_directions=len(angles),
                 by_camera=view_errors,
                 annotated_mean_px=reprojection,median_limb_angle_deg=direction,action_ok=action_ok,
                 contacts_observed=item["row"]["contact"],contacts_predicted=logits[0].sigmoid().tolist(),
                 palms=palms,contact_ok=contact_ok,seat_gap_mm=gap,seat_ok=seat_ok,
                 collision_ok=collision_ok,combined=bool(action_ok and contact_ok and collision_ok and seat_ok),
                 image_sha256=item["hashes"],postprocessing=False,geometry=geometry)
    folder = OUTPUT / stage / item["row"]["id"]
    pilot.BASE.base.shared.lift.export(folder, runtime.body, q[0],t[0])
    pilot.write(folder/"checks.json", check)
    return check


def run():
    torch.manual_seed(SEED)
    runtime, prior, normal, model = read_network()
    rows = pilot.read(HERE/"labels.json")["cases"]
    if len(rows) != len(SPLITS) or {r["id"]:r["split"] for r in rows} != SPLITS:
        raise ValueError("Expected the preregistered train and holdout case identities")
    train = [init_case(runtime,prior,normal,r) for r in rows if r["split"] == "train"]
    if any(not i["marks"] for i in train):
        raise ValueError("Training needs human-reviewed 2D points")
    regions = palm_regions(runtime.body)
    palm_model = pilot.PalmSurface(runtime.body,regions)
    old_rows = pilot.read(HERE.parent/"references/pilot.json")["examples"]
    with torch.no_grad():
        old = pilot.make_data(runtime,prior,normal,old_rows)
    # Freeze normalization, feature backbone and seed model; adapt the pilot's learned output layers.
    for p in model.latent.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0007, weight_decay=.003)
    before = {i["row"]["id"]:evaluate(model,i,runtime,normal,regions,"baseline") for i in train}
    logs = []
    for step in range(1,STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        weak = torch.stack([weak_loss(model,i,palm_model,normal["fixed"]) for i in train]).mean()
        replay = pilot.batch_loss(model,old,torch.randperm(len(old_rows))[:4])
        loss = weak + .30 * replay
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        optimizer.step()
        if step in (1,10,20,30,STEPS):
            logs.append(dict(step=step,loss=float(loss.detach()),ai=float(weak.detach()),synthetic=float(replay.detach())))
    checkpoint = OUTPUT/"weak_40.pt"
    torch.save({"state":model.state_dict(),"seed":SEED,"steps":STEPS,
                "parent":pilot.digest(PILOT_RESULTS/"weights.pt")}, checkpoint)
    # Load the original and read the holdout only after the adapted weights are written.
    _, _, _, original = read_network()
    test = [init_case(runtime,prior,normal,r) for r in rows if r["split"] == "holdout"]
    if {h for i in train for h in i["hashes"]} & {h for i in test for h in i["hashes"]}:
        raise ValueError("Train and held-out inputs contain identical RGB files")
    before.update({i["row"]["id"]:evaluate(original,i,runtime,normal,regions,"baseline") for i in test})
    after = {i["row"]["id"]:evaluate(model,i,runtime,normal,regions,"adapted") for i in train+test}
    checks = dict(seed=SEED, steps=STEPS, weights_sha256=pilot.digest(checkpoint), parent_sha256=pilot.digest(PILOT_RESULTS/"weights.pt"),
                  labels_sha256=pilot.digest(HERE/"labels.json"), losses=logs, before=before, after=after)
    pilot.write(OUTPUT/"metrics.json",checks)
    for key in SPLITS:
        print(key, [(s[key]["annotated_mean_px"],s[key]["contact_ok"],s[key]["collision_ok"],s[key]["combined"]) for s in (before,after)],flush=True)


@torch.no_grad()
def predict(case, furniture, output):
    """Run the adapted network on an unlabeled RGB triplet."""
    if output.exists() or not output.resolve().is_relative_to(pilot.PROJECT):
        raise ValueError("Choose a new output folder in Azimuth")
    runtime, prior, normal, model = read_network()
    checkpoint = OUTPUT / "weak_40.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["parent"] != pilot.digest(PILOT_RESULTS / "weights.pt"):
        raise ValueError("Different parent pilot weights")
    model.load_state_dict(state["state"])
    asset = pilot.feet.geometry(furniture)
    tokens = pilot.read_images(runtime,case,asset)
    if len(tokens) != 3:
        raise ValueError("Provide three registered images")
    features, initial = pilot.observations(prior,normal,tokens[None],pilot.geometry_features(asset)[None])
    packed, logits = model.eval()(features,initial)
    q,t = unpack_pose(packed,normal["fixed"])
    pilot.BASE.base.shared.lift.export(output,runtime.body,q[0],t[0])
    geometry,_ = runtime.measurement(q[0],t[0],asset)
    vertices,_ = runtime.body(q[0],t[0])
    pilot.write(output/"checks.json",dict(
        geometry=geometry, palms=measure_palms(vertices.numpy(),asset,palm_regions(runtime.body)),
        predicted_contact=logits[0].sigmoid().tolist(),weights_sha256=pilot.digest(checkpoint),postprocessing=False))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    commands = arg.add_subparsers(dest="command")
    commands.add_parser("train")
    inference = commands.add_parser("predict")
    for option in ("case","furniture","output"):
        inference.add_argument("--"+option,type=Path,required=True)
    args = arg.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.command == "predict":
        predict(args.case,args.furniture,args.output)
    else:
        run()
