"""Load a local, frozen L4 checkpoint and predict from runtime observations."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from azimuth.body import BodyModel, save_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from .features import make_features
from .residual import ResidualPoseNet, compose_pose


def load_asset_paths(path, required):
    entries = read_json(path)
    allowed = {"manifest", "cad", "template", "blender", "detector", "track"}
    if set(entries) - allowed or not set(required) <= set(entries):
        raise ValueError("Invalid local asset path manifest")
    return {name: (path.parent / entries[name]).resolve() for name in required if name in entries}


def load_checkpoint(path, body, template, cad):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["schema"] != "azimuth-l4-checkpoint/1" or payload["template_sha256"] != sha256(template)
            or payload["cad_sha256"] != sha256(cad)):
        raise ValueError("L4 checkpoint requires its exact neutral body and raw CAD")
    net = ResidualPoseNet(body.parents)
    net.load_state_dict(payload["state"], strict=True)
    return net.eval(), payload


@torch.no_grad()
def predict_coarse(net, body, sample):
    shift, delta = net(sample["nodes"], sample["views"], sample["valid"])
    q, t, _ = compose_pose(sample["q"], sample["t"], shift, delta)
    vertices, joints = body(q, t)
    if not all(torch.isfinite(x).all() for x in (q, t, vertices, joints)):
        raise ValueError("Non-finite L4 prediction")
    return q, t, vertices, joints, shift, delta


def run(observation, initial, assets, checkpoint, output):
    started = perf_counter()
    torch.set_num_threads(2)
    body = BodyModel(assets["template"])
    net, state = load_checkpoint(checkpoint, body, assets["template"], assets["cad"])
    sample = make_features(body, observation, initial, assets["cad"], assets["template"])
    q, t, vertices, joints, shift, delta = predict_coarse(net, body, sample)
    output.mkdir(parents=True, exist_ok=False)
    save_pose(output / "pose.npz", q.numpy(), t.numpy())
    np.savez_compressed(output / "geometry.npz", vertices=vertices.numpy(), joints=joints.numpy(),
                        q_native=q.numpy(), t_native_m=t.numpy(), faces=body.faces)
    doc = read_json(observation)
    result = dict(schema="azimuth-l4-prediction/1", pose_id=doc["pose_id"], status="predicted",
                  observations_sha256=sha256(observation), g1_sha256=sha256(initial), frame_ids=[r["id"] for r in doc["cameras"]],
                  observed_node_counts=sample["valid"].sum(dim=-1).tolist(),
                  root_shift_m=shift.tolist(), rotation_increment_6d=delta.tolist(),
                  step=state["step"], checkpoint_sha256=sha256(checkpoint),
                  template_sha256=sha256(assets["template"]), cad_sha256=sha256(assets["cad"]),
                  pose_sha256=sha256(output / "pose.npz"), geometry_sha256=sha256(output / "geometry.npz"),
                  seconds=perf_counter()-started)
    write_json(output / "prediction.json", result)
    return result
