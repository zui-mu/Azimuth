"""Fit the first clean armrest cases and compare two disjoint camera triplets."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "code"), str(HERE.with_name("direct_pose_geometry_study"))]
from direct_model import BASE, RESULTS, digest, feet, loaded, model_inputs
from azimuth.body import load_pose
from azimuth.collision import assess_mesh
from azimuth.training.mesh_training import _BodySubset
from azimuth.training.pose_net import pack_pose, unpack_pose
from azimuth.training.geometry_pose_net import project_joints

SIDES = ("left", "right")
ACTIONS = ("neutral", "left_rest", "right_rest", "left_reach", "right_reach")
TRIPLETS = {"fitted": (0, 2, 4), "alternate": (1, 3, 5)}
SEED = 343701


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def geometry_features(asset):
    values = []
    for side in SIDES:
        surface = asset["armrests"][side]
        values.extend((*surface["x"], *surface["y"], surface["z"]))
    return torch.tensor(values, dtype=torch.float32)


def read_images(runtime, folder, asset):
    registration = read(folder / "registration.json")
    cameras = sorted(read(folder / "cameras.json"), key=lambda row: row["id"])
    if registration["furniture"] != asset["id"] or len({c["id"] for c in cameras}) != len(cameras):
        raise ValueError(f"Invalid camera or furniture registration at {folder}")
    local = feet.local_cameras(cameras, registration["world_from_furniture"])
    return runtime.tokens(folder, local, asset)


@torch.no_grad()
def observations(model, normal, tokens, geometry):
    raw = model(tokens)
    initial = raw * normal["scale"] + normal["mean"]
    image = model.core.appearance.view(tokens[..., :2384])
    vector = torch.cat((image[:, 0], image.mean(1), image.amax(1), raw, geometry), dim=1)
    return vector, initial


class ArmrestPilot(nn.Module):
    """Use calibrated visual features, the prior pose and the measured top surfaces."""

    def __init__(self, samples):
        super().__init__()
        self.register_buffer("center", samples.mean(0))
        self.register_buffer("spread", samples.std(0, unbiased=False).clamp_min(.025))
        self.latent = nn.Sequential(nn.Linear(samples.shape[1], 128), nn.LayerNorm(128),
                                    nn.SiLU(), nn.Linear(128, 96), nn.SiLU())
        self.contact = nn.Linear(96, 2)
        self.delta = nn.Linear(98, 69)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        # The last three channels are translations in metres, the rest radians.
        scale = torch.full((69,), .20)
        for joint in (13, 14, 16, 17, 18, 19, 20, 21):
            scale[3 * joint:3 * joint + 3] = 1.
        scale[-3:] = .04
        self.register_buffer("scale", scale)

    def forward(self, observations, initial):
        features = self.latent(((observations - self.center) / self.spread).clamp(-8., 8.))
        logits = self.contact(features)
        correction = self.delta(torch.cat((features, logits.sigmoid()), 1))
        return initial + correction * self.scale, logits


class PalmSurface(nn.Module):
    def __init__(self, body, regions):
        super().__init__()
        groups = [np.asarray(regions[side][area], dtype=np.int64)
                  for side in SIDES for area in ("heel", "radial", "ulnar")]
        ids = torch.from_numpy(np.unique(np.concatenate(groups)))
        self.skin = _BodySubset(body, ids)
        for index, group in enumerate(groups):
            self.register_buffer(f"part_{index}", torch.searchsorted(ids, torch.from_numpy(group)))

    def forward(self, pose, translation):
        vertices, joints = torch.vmap(self.skin)(pose, translation)
        centers = [vertices[:, getattr(self, f"part_{i}")].mean(dim=1) for i in range(6)]
        return torch.stack(centers, dim=1).unflatten(1, (2, 3)), joints


def make_data(runtime, model, normal, rows):
    from armrest_reference import palm_regions
    regions = palm_regions(runtime.body)
    palms = PalmSurface(runtime.body, regions)
    images, geometry, poses, trans = [], [], [], []
    receipts = {}
    assets = {}
    for row in rows:
        name = row["furniture"]
        if name not in assets:
            assets[name] = feet.geometry(HERE / "furniture" / name)
        asset = assets[name]
        folder = HERE / "captures" / "cases" / row["id"] / "views"
        receipt = read(folder / "capture.json")
        for file, stamp in receipt["images"].items():
            if digest(folder / file) != stamp:
                raise ValueError(f"Image checksum changed at {folder / file}")
        receipts[row["id"]] = dict(capture=digest(folder / "capture.json"),
                                   cameras=digest(folder / "cameras.json"),
                                   registration=digest(folder / "registration.json"),
                                   target=digest(HERE / row["pose_file"]))
        image = read_images(runtime, folder, asset)
        if len(image) != 6:
            raise ValueError(f"Expected six distinct calibrated views for {row['id']}")
        images.append(image)
        geometry.append(geometry_features(asset))
        pose, t = load_pose(HERE / row["pose_file"])
        poses.append(torch.from_numpy(pose))
        trans.append(torch.from_numpy(t))
    if len({(r["family"], r["action"], r["furniture"]) for r in rows}) != len(rows):
        raise ValueError("Expected unique family-action-furniture rows")
    if set(r["action"] for r in rows) != set(ACTIONS):
        raise ValueError(f"Expected the five actions {ACTIONS}")
    tokens, geometry = torch.stack(images), torch.stack(geometry)
    q, t = torch.stack(poses), torch.stack(trans)
    if not torch.allclose(q[:, 22:], normal["fixed"][None, 22:].expand_as(q[:, 22:]), atol=1e-5):
        raise ValueError("Reference and prediction must use the same fixed fingers and face")
    labels = torch.tensor([[r["action"] == side + "_rest" for side in SIDES] for r in rows]).float()
    target_palm, target_joint = palms(q, t)
    view_inputs = {k: observations(model, normal, tokens[:, v], geometry) for k, v in TRIPLETS.items()}
    meshes = {name:runtime.constraints(asset) for name, asset in assets.items()}
    surfaces = torch.stack([meshes[r["furniture"]].vertices(one_q[None], one_t[None])[0]
                            for r, one_q, one_t in zip(rows, q, t)])
    return dict(rows=rows, assets=assets, features=view_inputs, q=q, t=t, tokens=tokens,
                palm_model=palms, palm_regions=regions, target_palm=target_palm.detach(),
                target_joint=target_joint.detach(), target_pose=pack_pose(q,t), labels=labels,
                meshes=meshes, surfaces=surfaces, fixed=normal["fixed"], receipts=receipts)


def batch_loss(model, data, ix):
    features, initial = data["features"]["fitted"]
    packed, logits = model(features[ix], initial[ix])
    pose, t = unpack_pose(packed, data["fixed"])
    palms, joints = data["palm_model"](pose, t)
    labels = data["labels"][ix]
    # Every clean view has a Blender reference, with no rendered occlusion metadata.
    # Projection supervises whether the skeleton remains in the input views.
    cameras = data["tokens"][ix][:, TRIPLETS["fitted"], 1170:1186]
    arm = [16,17,18,19,20,21]
    projection, _ = project_joints(joints[:, arm], cameras)
    gold, depth = project_joints(data["target_joint"][ix][:, arm], cameras)
    visible = (depth > .05) & (gold >= 0).all(-1) & (gold <= 1).all(-1)
    proj_errors = F.smooth_l1_loss(projection/.05, gold/.05, reduction="none").mean(-1)
    projection_loss = (visible * proj_errors).sum() / visible.sum().clamp_min(1)
    palm_error = F.smooth_l1_loss(palms / .045, data["target_palm"][ix] / .045, reduction="none")
    loss = ((palm_error * (1 + labels[:, :, None, None])).mean() +
            F.smooth_l1_loss(joints[:, :22] / .04, data["target_joint"][ix, :22] / .04) +
            .35 * F.smooth_l1_loss(packed[:, :66] / .25, data["target_pose"][ix, :66] / .25) +
            .2 * projection_loss + .4 * F.binary_cross_entropy_with_logits(logits, labels))
    names = [data["rows"][i]["furniture"] for i in ix.tolist()]
    for name, mesh in data["meshes"].items():
        mask = torch.tensor([key == name for key in names])
        if mask.any():
            predicted = mesh.vertices(pose[mask], t[mask])
            terms = mesh.losses(predicted, data["surfaces"][ix[mask]])
            loss = loss + mask.float().mean() * (.1 * terms["mesh"] + .35 * terms["chair_penetration"]
                        + .35 * terms["floor_penetration"] + .15 * terms["seat_contact"]
                        + .05 * terms["sole_contact"])
    return loss


def paired_heights(results, data):
    """Measure how far each hand follows the 50 mm change in support."""
    pairs = []
    indexed = {(r["family"], r["action"], r["furniture"]):r for r in results}
    low, high = sorted(data["assets"], key=lambda name: data["assets"][name]["armrests"]["right"]["z"])
    for family in sorted({r["family"] for r in results}):
        for action in ACTIONS:
            lo, hi = indexed[family, action, low], indexed[family, action, high]
            shifts = {side:1000*(hi["contact"][side]["palm_z_m"] - lo["contact"][side]["palm_z_m"])
                      for side in SIDES}
            pairs.append(dict(family=family,action=action,delta_palm_z_mm=shifts))
    return pairs


@torch.no_grad()
def evaluate(runtime, data, packed, name, save_folder):
    from armrest_reference import measure_palms
    q, t = unpack_pose(packed, data["fixed"])
    palm, j = data["palm_model"](q, t)
    results = []
    for i, row in enumerate(data["rows"]):
        asset = data["assets"][row["furniture"]]
        vertices, _ = runtime.body(q[i], t[i])
        geometry = assess_mesh(vertices.numpy(), runtime.body.faces, asset, runtime.body.template)
        contact = measure_palms(vertices.numpy(), asset, data["palm_regions"])
        contacts = [bool(contact[s]["contact"]) for s in SIDES]
        expected = data["labels"][i].bool().tolist()
        gap = BASE.seat_gap(geometry)
        collision = bool(BASE.clear(geometry))
        seat = gap is not None and -.1 <= gap <= 5.
        # For this clean overfit diagnostic the metric is nearest reference-arm
        # configuration among this family's five actions on this furniture.
        choices = [k for k, other in enumerate(data["rows"])
                   if (other["family"], other["furniture"]) == (row["family"], row["furniture"])]
        if len(choices) != 5:
            raise ValueError("Missing matched reference action on this layout")
        arm = [18,19,20,21]
        predicted = j[i, arm] - j[i, [16,17,16,17]]
        target = data["target_joint"][choices][:, arm] - data["target_joint"][choices][:, [16,17,16,17]]
        nearest = choices[(target-predicted).square().mean((1,2)).argmin().item()]
        action = data["rows"][nearest]["action"]
        correct = action == row["action"]
        result = dict(id=row["id"], family=row["family"], furniture=row["furniture"], action=row["action"],
                      measured_action=action, action_ok=correct, contact_ok=expected==contacts,
                      collision_ok=collision, seat_ok=seat, combined=bool(correct and expected==contacts and collision and seat),
                      palm_mm=float((palm[i]-data["target_palm"][i]).norm(dim=-1).mean()*1000),
                      wrist_mm=float((j[i,20:22]-data["target_joint"][i,20:22]).norm(dim=-1).mean()*1000),
                      contact=contact, ground_penetration_mm=geometry["ground_penetration_mm"],
                      seat_gap_mm=gap, colliding_parts=[k for k,n in geometry["intersecting_triangles_by_component"].items() if n],
                      full_checks=geometry, raw_pose69=packed[i].tolist())
        results.append(result)
        if save_folder:
            BASE.base.shared.lift.export(save_folder / name / row["id"], runtime.body, q[i], t[i])
    summary = {field:sum(row[field] for row in results)
               for field in ("action_ok","contact_ok","collision_ok","seat_ok","combined")}
    summary.update(n=len(results), wrist_mm=float(np.mean([r["wrist_mm"] for r in results])),
                   palm_mm=float(np.mean([r["palm_mm"] for r in results])))
    return dict(summary=summary, cases=results, paired_height_response=paired_heights(results,data))


def source():
    runtime, old, normal = model_inputs()
    entry = read(RESULTS / "selection.json")["results"]["C"]["representative"]
    expected = read(RESULTS / "blind.json")["weights_sha256"]
    if digest(RESULTS / "selection.json") != expected:
        raise ValueError("Original C selection does not match its recorded checksum")
    return runtime, loaded(old, entry, "C").requires_grad_(False), normal, entry["sha256"]


def train():
    started = perf_counter()
    torch.manual_seed(SEED)
    runtime, prior, normal, prior_sha = source()
    rows = read(HERE / "references" / "pilot.json")["examples"]
    with torch.no_grad():
        data = make_data(runtime, prior, normal, rows)
    features, _ = data["features"]["fitted"]
    model = ArmrestPilot(features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.002)
    folder = HERE / "results" / "pilot"
    folder.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        base = {name:evaluate(runtime, data, initial, name, None)
                for name, (_,initial) in data["features"].items()}
    losses = []
    for step in range(1,101):
        ix = torch.randperm(len(rows))[:8]
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, data, ix)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            losses.append(dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm)))
            print("step", step, losses[-1], flush=True)
    model.eval()
    with torch.no_grad():
        trained = {name:evaluate(runtime, data, model(features, initial)[0], name, folder / "meshes")
                   for name,(features, initial) in data["features"].items()}
        # Keep the same furniture and swap to another action's complete image triplet.
        # Targets remain those of the original row. A useful model now scores worse.
        features, initial = data["features"]["fitted"]
        swap = [next(i for i,r in enumerate(rows) if r["family"]==row["family"]
                and r["furniture"]==row["furniture"] and r["action"]==ACTIONS[(ACTIONS.index(row["action"])+1)%len(ACTIONS)])
                for row in rows]
        shuffled = evaluate(runtime,data,model(features[swap],initial[swap])[0],"shuffled",None)
    torch.save(dict(state=model.state_dict(),prior_sha256=prior_sha,seed=SEED), folder/"weights.pt")
    write(folder / "evaluation.json", dict(seed=SEED,steps=100,
          training_triplet=TRIPLETS["fitted"],alternate_triplet=TRIPLETS["alternate"],
          families=sorted({r["family"] for r in rows}), original_c_sha256=prior_sha,
          checkpoint_sha256=digest(folder/"weights.pt"), data_manifest_sha256=digest(HERE/"references/pilot.json"),
          receipts=data["receipts"], history=losses,baseline=base,trained=trained,shuffled_input=shuffled,
          elapsed_seconds=perf_counter()-started))
    for group,out in (("original C",base),("pilot",trained)):
        for name,result in out.items():
            print(group, name, result["summary"], flush=True)
    print("shuffled", shuffled["summary"], flush=True)


@torch.no_grad()
def predict(case, furniture, output):
    if output.exists() or not output.resolve().is_relative_to(PROJECT):
        raise ValueError("Choose a new output folder in the project")
    runtime, prior, normal, sha = source()
    asset = feet.geometry(furniture)
    tokens = read_images(runtime, case, asset)
    if len(tokens) != 3:
        raise ValueError("Provide three calibrated RGB views; the first sorted camera is the main view")
    checkpoint = torch.load(HERE/"results/pilot/weights.pt",weights_only=True,map_location="cpu")
    if checkpoint["prior_sha256"] != sha:
        raise ValueError("Different original C checkpoint")
    obs, initial = observations(prior, normal, tokens[None], geometry_features(asset)[None])
    net = ArmrestPilot(obs)
    net.load_state_dict(checkpoint["state"])
    packed, logits = net.eval()(obs, initial)
    q, t = unpack_pose(packed, normal["fixed"])
    BASE.base.shared.lift.export(output,runtime.body,q[0],t[0])
    check, _ = runtime.measurement(q[0],t[0],asset)
    from armrest_reference import palm_regions, measure_palms
    vertices, _ = runtime.body(q[0],t[0])
    palms = measure_palms(vertices.numpy(),asset,palm_regions(runtime.body))
    write(output/"checks.json",dict(geometry=check,palms=palms,predicted_contact=logits.sigmoid()[0].tolist(),
                                    postprocessing=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("train")
    args_predict = sub.add_parser("predict")
    for key in ("case","furniture","output"):
        args_predict.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.command == "train":
        train()
    else:
        predict(args.case,args.furniture,args.output)
