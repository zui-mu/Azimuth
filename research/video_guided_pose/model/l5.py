"""Load one L5 architecture checkpoint against a per-case CAD and camera lock."""

from time import perf_counter

import numpy as np
import torch

from azimuth.body import BodyModel, save_pose
from ..asset_contract import sha256
from ..assets.roundtrip import write_json
from ..dataset.l5_contract import load_runtime
from .features import encode_features
from .predict import predict_coarse
from .residual import ResidualPoseNet


CHECKPOINT = "azimuth-l5-checkpoint/2"
FEATURES = "four_views_metric_cad_body22/1"


def make_initial_checkpoint(body, template, training_cads, output):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1701)
        net = ResidualPoseNet(body.parents)
    torch.save(dict(schema=CHECKPOINT, features=FEATURES, template_sha256=sha256(template),
                    body_parents=list(body.parents), state=net.state_dict(),
                    training_cad_sha256=sorted(training_cads), step=0, seed=1701), output)


def load_checkpoint(path, body, template):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if (raw["schema"] != CHECKPOINT or raw["features"] != FEATURES
            or raw["template_sha256"] != sha256(template) or tuple(raw["body_parents"]) != body.parents):
        raise ValueError("L5 checkpoint does not match the original body and feature contract")
    net = ResidualPoseNet(body.parents)
    net.load_state_dict(raw["state"], strict=True)
    return net.eval(), raw


def run(observation, initial, assets, checkpoint, output):
    start = perf_counter()
    torch.set_num_threads(2)
    doc, packet, tri = load_runtime(observation, initial, assets["cad"], assets["surfaces"], assets["template"])
    body = BodyModel(assets["template"])
    net, state = load_checkpoint(checkpoint, body, assets["template"])
    sample = encode_features(body, doc, packet, tri, initial, assets["cad"])
    q, t, vertices, joints, shift, delta = predict_coarse(net, body, sample)
    output.mkdir(parents=True, exist_ok=False)
    pose, geometry = output/"pose.npz", output/"geometry.npz"
    save_pose(pose, q.numpy(), t.numpy())
    np.savez_compressed(geometry, vertices=vertices.numpy(), joints=joints.numpy(),
                        q_native=q.numpy(), t_native_m=t.numpy(), faces=body.faces)
    receipt = dict(schema="azimuth-l5-prediction/2", status="predicted", pose_id=doc["pose_id"],
                   furniture_id=doc["furniture_id"], step=state["step"], checkpoint_sha256=sha256(checkpoint),
                   cad_sha256=doc["cad_sha256"], surface_sha256=doc["surface_sha256"],
                   template_sha256=doc["template_sha256"], observations_sha256=sha256(observation),
                   fit_ids=doc["fit_ids"], camera_sha256=doc["camera_sha256"], initial_sha256=sha256(initial),
                   training_cad_seen=doc["cad_sha256"] in state["training_cad_sha256"],
                   root_shift_m=shift.tolist(), rotation_increment_6d=delta.tolist(),
                   pose_sha256=sha256(pose), geometry_sha256=sha256(geometry), seconds=perf_counter()-start)
    write_json(output/"prediction.json", receipt)
    return receipt
