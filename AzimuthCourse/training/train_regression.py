"""Course-2 Pose Regression: inspect, zero-update dry-run, and shared-network parity."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from azimuth.core.assets import asset_path, unified_assets_dir
from azimuth.prediction.unified._core.body import BodyModel
from azimuth.prediction.unified._core.contact_data import load_inputs, read, read_triplet
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.mesh_training import MeshTraining
from azimuth.prediction.unified._core.pose_train import EVAL_JOINTS
from azimuth.prediction.unified._core.upper_surface import mesh_lookup
from training.checkpoints import load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.losses.pose_regression_loss import (
    TrainingUpperSurfaceContact, reconstruct_joints, upper_loss,
)
from training.models.pose_regression import SharedUpperPose, TrainableUpperPose

COURSE_ROOT = Path(__file__).resolve().parents[1]
CASE = COURSE_ROOT / "examples/cases/fresh_rest"
FURNITURE = COURSE_ROOT / "examples/furniture/armchair_high/furniture.json"
CONFIG_PATH = COURSE_ROOT / "configs" / "training" / "pose_regression.yaml"
REGRESSION_CONSUMED = ("variant", "seed", "checkpoint_step", "gradient_clip")
REGRESSION_METADATA = ("schema", "status", "model_class", "shared_inference_network",
                       "checkpoint_sha256", "initializer", "frozen_components",
                       "trainable_components", "loss", "loss_weights", "optimizer",
                       "learning_rate", "weight_decay", "steps", "short_steps",
                       "checkpoint_steps", "variants", "selection", "data")


def _config():
    config, meta = load_training_config(CONFIG_PATH)
    fields = validate_fields(config, consumed=REGRESSION_CONSUMED, metadata=REGRESSION_METADATA,
                             required=("variant", "seed", "checkpoint_step", "gradient_clip"))
    if config["variant"] not in ("regress", "ik") or type(config["seed"]) is not int:
        raise ValueError("Pose Regression variant/seed invalid")
    if type(config["checkpoint_step"]) is not int or config["checkpoint_step"] < 1 or config["gradient_clip"] <= 0:
        raise ValueError("Pose Regression checkpoint_step/gradient_clip invalid")
    return config, {"meta": meta, **fields}


def _load_model(config):
    saved, identity = load_checkpoint("regress900")
    if saved.get("variant") != config["variant"] or saved.get("step") != config["checkpoint_step"]:
        raise ValueError("Frozen regression checkpoint disagrees with training config")
    body = BodyModel(asset_path("smplx_neutral"))
    model = TrainableUpperPose(body, saved["model_state"])
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    return model, body, saved, identity


def inspect():
    config, config_info = _config()
    model, body, saved, identity = _load_model(config)
    return {
        "stage": "inspect",
        "checkpoint": identity,
        "config": config_info,
        "variant": saved.get("variant"),
        "step": saved.get("step"),
        "model_class": f"{TrainableUpperPose.__module__}.{TrainableUpperPose.__qualname__}",
        "shared_inference_class": f"{SharedUpperPose.__module__}.{SharedUpperPose.__qualname__}",
        "all_parameters": parameter_summary(model),
        "trainable_parameter_count": sum(p.numel() for p in model.trainable_parameters()),
        "frozen_parameter_count": sum(p.numel() for p in model.frozen_parameters()),
        "trainable_prefixes": sorted({name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad}),
        "optimizer_steps": 0,
        "updated": False,
    }


def dry_run():
    config, config_info = _config()
    model, body, saved, identity = _load_model(config)
    asset = read(FURNITURE)
    regions = read(asset_path("unified.palm_regions"))
    triplet = read_triplet(CASE, FURNITURE)
    images_u8, cameras = load_inputs(triplet)
    images = images_u8[None].float()[0] / 127.5 - 1.0
    images = images[None]
    cameras = cameras[None]
    boxes, box_mask, supports = contact_geometry_inputs(asset, 1, "cpu")
    model.train()
    for p in model.trainable_parameters():
        p.requires_grad_(True)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    before_hash = state_hash(model.state_dict())
    model.zero_grad(set_to_none=True)
    # Shared forward yields initial pose/details, used to build a deterministic dry-run batch.
    with torch.no_grad():
        raw, details = model(images, cameras, boxes, box_mask, supports, evidence={})
        upper = details["upper"]
        pose = upper["final_pose"].detach()
        translation = upper["translation"].detach()
        joints = reconstruct_joints(body, pose, translation).detach()
    contact = TrainingUpperSurfaceContact(body, regions)
    mesh = MeshTraining(body, asset, representative_count=144,
                        extra_indices=contact.extra_indices.tolist())
    palm_ids = torch.stack([
        mesh_lookup(mesh, getattr(contact, f"{side}_{part}"))
        for side in ("left", "right") for part in ("heel", "radial", "ulnar")
    ]).reshape(2, 3, -1)
    reference = mesh.vertices(pose, translation).detach()
    packed = (
        images, cameras,
        torch.zeros(1, 3, len(EVAL_JOINTS), 2),
        torch.ones(1, 3, len(EVAL_JOINTS), dtype=torch.bool),
        pose, translation, joints, reference,
        torch.zeros(1, 2, dtype=torch.bool), torch.zeros(1, 2, dtype=torch.bool), None,
    )
    generator = torch.Generator().manual_seed(config["seed"] + 1)
    noise = torch.Generator().manual_seed(config["seed"] + 23)
    model.train()
    loss, terms = upper_loss(
        model, body, contact, packed, asset, mesh, palm_ids, generator,
        evidence={}, rail_known=torch.ones(1, 2, dtype=torch.bool),
        thigh_known=torch.ones(1, 2, dtype=torch.bool), pairs=[], noise=noise,
    )
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),
                                                    config["gradient_clip"], error_if_nonfinite=True)
    trainable_grads = {
        name: {"finite": bool(p.grad is not None and torch.isfinite(p.grad).all()),
               "norm": float(p.grad.norm()) if p.grad is not None else None}
        for name, p in model.named_parameters() if p.requires_grad
    }
    frozen_with_grad = [name for name, p in model.named_parameters()
                        if not p.requires_grad and p.grad is not None
                        and p.grad.abs().sum() > 0]
    unchanged = all(torch.equal(value, before[name]) for name, value in model.named_parameters())
    return {
        "stage": "dry-run",
        "checkpoint": identity,
        "config": config_info,
        "variant": saved.get("variant"),
        "step": saved.get("step"),
        "optimizer_steps": 0,
        "updated": False,
        "parameters_unchanged": unchanged,
        "parameter_state_unchanged": state_hash(model.state_dict()) == before_hash,
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "trainable_gradients": trainable_grads,
        "frozen_parameters_with_grad": frozen_with_grad,
        "frozen_parameters_unchanged": unchanged,
        "parts": {key: float(value.detach()) for key, value in terms.items()
                  if isinstance(value, torch.Tensor)},
        "fixture": "fresh_rest real RGB + armchair_high CAD; synthetic reference batch from fixed initial pose (not historical supervision)",
        "batch_shape": {"images": list(images.shape), "cameras": list(cameras.shape),
                        "supports": list(supports.shape), "pose": list(pose.shape)},
        "trainable_components": ["regressors", "states"],
        "frozen_component": "backbone",
        "shared_model_class": f"{SharedUpperPose.__module__}.{SharedUpperPose.__qualname__}",
        "pixel_visibility_note": "zero pixels/visibility dry-run fixture; objective structure and gradients only",
    }


def evaluate():
    config, config_info = _config()
    model, body, saved, identity = _load_model(config)
    asset = read(FURNITURE)
    regions = read(asset_path("unified.palm_regions"))
    triplet = read_triplet(CASE, FURNITURE)
    images_u8, cameras = load_inputs(triplet)
    images = (images_u8[None].float()[0] / 127.5 - 1.0)[None]
    cameras = cameras[None]
    boxes, box_mask, supports = contact_geometry_inputs(asset, 1, "cpu")
    contact = TrainingUpperSurfaceContact(body, regions)
    mesh = MeshTraining(body, asset, representative_count=144,
                        extra_indices=contact.extra_indices.tolist())
    with torch.inference_mode():
        raw, details = model(images, cameras, boxes, box_mask, supports, evidence={})
        upper = details["upper"]
        pose, trans = upper["final_pose"], upper["translation"]
        joints = reconstruct_joints(body, pose, trans)
        vertices = mesh.vertices(pose, trans)
    return {
        "stage": "evaluate",
        "evaluation_scope": "single real-course RGB/CAD smoke; no historical 541-group re-score in Course-2",
        "checkpoint": identity,
        "config": config_info,
        "variant": saved.get("variant"),
        "step": saved.get("step"),
        "output_pose_shape": list(pose.shape),
        "output_joints_shape": list(joints.shape),
        "mesh_shape": list(vertices.shape),
        "finite": bool(torch.isfinite(pose).all() and torch.isfinite(vertices).all()),
        "optimizer_steps": 0,
        "updated": False,
        "historical_metrics_not_replayed": {
            "development_groups": 48, "evaluation_groups": 541,
            "selection": "validation guard rank; regress step 900 selected",
        },
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    if args.inspect:
        result = inspect()
    elif args.dry_run:
        result = dry_run()
    else:
        result = evaluate()
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
