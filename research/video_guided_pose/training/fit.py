"""One deterministic four-pose L4 connectivity run, with no refinement."""

from datetime import datetime, timezone
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from azimuth.body import BodyModel, axis_angle_to_matrix
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import check_hash, load_supervision
from ..model.features import make_features
from ..model.predict import predict_coarse
from ..model.residual import ResidualPoseNet, compose_pose
from ..observations.keypoints import JOINT_IDS


WEIGHTS = {"root": 2., "relative_joints": 1., "surface": 1.5, "root_rotation": .2,
           "local_rotation": .1, "reprojection": .05}


def vertex_sample(body, seed):
    labels = body.weights.argmax(dim=1).numpy()
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(labels == j)).tolist() for j in np.unique(labels)]
    selected = []
    while len(selected) < 1024:
        for group in groups:
            if group and len(selected) < 1024:
                selected.append(group.pop())
    return torch.tensor(sorted(selected), dtype=torch.long)


def prepare_target(cameras, label, sample):
    target = {key: torch.from_numpy(label[key]).to(torch.float32) for key in ("q", "joints", "vertices", "uv_px")}
    target["uv_px"] = target["uv_px"][:4]
    target["visible"] = torch.from_numpy(label["visible"][:4]) & sample["valid"][:, JOINT_IDS]
    # Two independently supported, noncollinear bone directions are a
    # conservative rotation-identity cue. Single segments are scored in 3D.
    supported = target["visible"].sum(dim=0) >= 2
    body_nodes = dict(zip(JOINT_IDS, supported.tolist(), strict=True))
    supported_pairs = {1: (1, 4), 2: (2, 5), 4: (4, 7), 5: (5, 8),
                       16: (16, 18), 17: (17, 19), 18: (18, 20), 19: (19, 21)}
    bend_pairs = {1: 7, 2: 8, 4: 1, 5: 2, 16: 20, 17: 21, 18: 16, 19: 17}
    local_mask = torch.zeros(21, dtype=torch.bool)
    for joint, pair in supported_pairs.items():
        other = bend_pairs[joint]
        if all(body_nodes.get(index, False) for index in (*pair, other)):
            a = target["joints"][pair[1]] - target["joints"][pair[0]]
            b = target["joints"][other] - target["joints"][joint]
            sine = torch.linalg.cross(a, b).norm() / (a.norm()*b.norm()).clamp_min(1.e-8)
            local_mask[joint-1] = sine >= .25
    target["local_mask"] = local_mask
    target["root_rotation_ok"] = sum(body_nodes.get(i, False) for i in (1, 2, 16, 17)) >= 3
    target["cameras"] = {key: torch.tensor([row[key] for row in cameras], dtype=torch.float32)
                         for key in ("K", "R", "t")}
    return target


def component_losses(body, q, t, rotations, indices, target):
    vertices, joints = body(q, t, vertex_indices=indices)
    goal = target["joints"]
    pose_matrices = axis_angle_to_matrix(target["q"][:22])
    cameras = target["cameras"]
    cam = joints[JOINT_IDS] @ cameras["R"].mT + cameras["t"][:, None]
    pixel = cam @ cameras["K"].mT
    projection = pixel[..., :2] / pixel[..., 2:].clamp_min(.04)
    visible = target["visible"] & (cam[..., 2] > .04)
    local = target["local_mask"]
    misfit = (rotations - pose_matrices).square().mean(dim=(-2, -1))
    reproj = F.smooth_l1_loss(projection / 20., target["uv_px"] / 20., reduction="none").mean(dim=-1)
    return dict(
        root=F.smooth_l1_loss(joints[0] / .05, goal[0] / .05),
        relative_joints=F.smooth_l1_loss((joints[:22]-joints[0]) / .05, (goal[:22]-goal[0]) / .05),
        surface=F.smooth_l1_loss(vertices / .05, target["vertices"][indices] / .05),
        root_rotation=misfit[0] * target["root_rotation_ok"],
        local_rotation=(misfit[1:] * local).sum() / local.sum().clamp_min(1),
        reprojection=(reproj * visible).sum() / visible.sum().clamp_min(1),
    )


def save_checkpoint(path, net, optimizer, assets, protocol, step, split_hash):
    payload = dict(schema="azimuth-l4-checkpoint/1", step=step, state=net.state_dict(),
                   optimizer=optimizer.state_dict(), random_state=torch.random.get_rng_state(),
                   template_sha256=sha256(assets["template"]), cad_sha256=sha256(assets["cad"]),
                   protocol_sha256=sha256(protocol), split_sha256=split_hash)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def fit(dataset, assets, protocol, output):
    doc = read_json(protocol)
    if not (doc["seed"] == 1701 and doc["steps"] == 300 and doc["smoke_steps"] == 20
            and doc["seconds"] == 1800 and doc["learning_rate"] == .0003):
        raise ValueError("Expected the registered, single L4-N1 configuration")
    manifest = read_json(dataset / "manifest.json")
    check_hash(protocol, manifest["protocol_sha256"])
    check_hash(dataset / "split.json", manifest["split_sha256"])
    for key in ("cad", "template"):
        check_hash(assets[key], manifest["asset_sha256"][key])
    cases = [c for c in read_json(dataset / "split.json")["cases"] if c["split"] == "train_seen"]
    if ([case["pose_id"] for case in cases] != doc["poses"] or len(cases) != 4
            or len({c["source_family"] for c in cases}) != 4 or any(c["fit_status"] != "fit" for c in cases)):
        raise ValueError("Four independently certified, successfully reconstructed training poses required")

    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(doc["seed"])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    body = BodyModel(assets["template"])
    net = ResidualPoseNet(body.parents)
    optimizer = torch.optim.AdamW(net.parameters(), lr=doc["learning_rate"], weight_decay=.01)
    indices = vertex_sample(body, doc["seed"])
    samples, targets = [], []
    for case in cases:
        ident = case["pose_id"]
        rt = dataset / "runtime" / ident
        obs = rt / "observations.json"
        check_hash(obs, case["runtime_manifest_sha256"])
        sample = make_features(body, obs, rt / "g1/coarse_pose.npz", assets["cad"], assets["template"])
        _, private = load_supervision(dataset / "supervision" / ident / "supervision.json", ident, "train_seen")
        samples.append(sample)
        targets.append(prepare_target(read_json(obs)["cameras"], private, sample))
        result = predict_coarse(net, body, sample)
        if not torch.equal(result[0], sample["q"]) or not torch.equal(result[1], sample["t"]):
            raise ValueError("Zero model must replay the input G1 parameters exactly")
        with np.load(rt / "g1/coarse_geometry.npz", allow_pickle=False) as geom:
            if any(np.max(np.abs(expected-result[i].numpy())) > 1.e-6
                   for expected, i in ((geom["vertices"], 2), (geom["joints"], 3))):
                raise ValueError("Zero model must replay the G1 mesh and skeleton")
    write_json(output / "preflight.json", dict(zero_pose_exact=4, four_pose_batch=[c["pose_id"] for c in cases],
                                             vertex_ids=indices.tolist(), units="metres", weights=WEIGHTS,
                                             rotation_supervision=[i["local_mask"].tolist() for i in targets],
                                             reprojection_counts=[int(i["visible"].sum()) for i in targets],
                                             started_utc=datetime.now(timezone.utc).isoformat()))
    save_checkpoint(output / "step-000.pt", net, optimizer, assets, protocol, 0, manifest["split_sha256"])
    batch = {key: torch.stack([s[key] for s in samples]) for key in ("nodes", "views", "valid", "q", "t")}
    initial_loss, verified_smoke, steps = None, False, 0
    nonzero = dict(root=0, local=0)
    stop = "updates_complete"
    with (output / "steps.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, doc["steps"]+1):
            if perf_counter()-started >= doc["seconds"]:
                stop = "wall_budget_exhausted"
                break
            optimizer.zero_grad(set_to_none=True)
            shift, rotations = net(batch["nodes"], batch["views"], batch["valid"])
            q, t, r = compose_pose(batch["q"], batch["t"], shift, rotations, preserve_identity=False)
            by_case = [component_losses(body, q[i], t[i], r[i], indices, targets[i]) for i in range(4)]
            means = {key: torch.stack([case[key] for case in by_case]).mean() for key in WEIGHTS}
            loss = sum(WEIGHTS[key] * value for key, value in means.items())
            if not torch.isfinite(loss):
                stop = "non_finite_loss"
                break
            loss.backward()
            gradients = {name: float(net_head.weight.grad.norm()) for name, net_head in
                         (("root", net.root), ("local", net.local))}
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):
                stop = "non_finite_gradient"
                break
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            steps = step
            numeric_loss = float(loss.detach())
            if initial_loss is None:
                initial_loss = numeric_loss
            if step <= doc["smoke_steps"]:
                for name, value in gradients.items():
                    nonzero[name] += int(value > 1.e-8)
            entry = dict(step=step, loss=numeric_loss, means={k: float(v.detach()) for k, v in means.items()},
                         gradients=gradients, seconds=perf_counter()-started)
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
            if step == doc["smoke_steps"]:
                verified_smoke = all(nonzero.values()) and numeric_loss < initial_loss
                if not verified_smoke:
                    stop = "smoke_failed"
                    break
            if step % 50 == 0 or step == doc["smoke_steps"]:
                save_checkpoint(output / f"step-{step:03d}.pt", net, optimizer, assets,
                                protocol, step, manifest["split_sha256"])
                print(step, round(numeric_loss, 5), gradients, flush=True)
    save_checkpoint(output / "last.pt", net, optimizer, assets, protocol, steps, manifest["split_sha256"])
    summary = dict(status="pass" if verified_smoke and stop == "updates_complete" else "partial",
                   effective_updates=steps, smoke_pass=verified_smoke, nonzero_smoke_steps=nonzero,
                   stop=stop, initial_loss=initial_loss, seconds=perf_counter()-started,
                   checkpoint_sha256=sha256(output / "last.pt"))
    write_json(output / "training.json", summary)
    return verified_smoke and stop in ("updates_complete", "wall_budget_exhausted")
