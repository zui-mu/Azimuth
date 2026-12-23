"""Course-2 Target Decoder: inspect, zero-update dry-run, and shared-structure parity."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from azimuth.core.assets import asset_path, unified_assets_dir
from azimuth.prediction.unified.runtime import UnifiedV1
from azimuth.prediction.unified._core.body import BodyModel
from azimuth.prediction.unified._core.contact_data import read
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.mesh_training import MeshTraining
from azimuth.prediction.unified._core.mirror_gate import MirrorGateInference
from azimuth.prediction.unified._core.mirror_frame import SagittalFrame, sagittal_basis
from training.checkpoints import load_checkpoint, parameter_summary, state_hash
from training.config import load_training_config, validate_fields
from training.datasets.target_decoder_dataset import default_data_paths, load_manifest_rows
from training.losses.pose_regression_loss import TrainingUpperSurfaceContact
from training.losses.target_decoder_loss import FROZEN, LOSS, training_loss
from training.models.target_decoder import (
    ForwardRailTargets, MirrorGateInference as SharedGate, RailBoxSDF,
    configure_rail_mesh,
)

COURSE_ROOT = Path(__file__).resolve().parents[1]
FURNITURE = COURSE_ROOT / "examples/furniture/armchair_high/furniture.json"
CONFIG_PATH = COURSE_ROOT / "configs" / "training" / "target_decoder.yaml"
DECODER_CONSUMED = ("loss_weights", "gradient_clip", "seed", "checkpoint_step",
                    "training_clearance_margin_m", "second_palm_ceiling_mm")
DECODER_METADATA = ("schema", "status", "model_class", "shared_inference_network",
                    "checkpoint_sha256", "checkpoint_origin", "frozen_backbone",
                    "frozen_components", "trainable_components", "init",
                    "forward_clearance_mm", "max_shift_mm", "optimizer", "lr",
                    "min_lr", "weight_decay", "decoder_steps", "short_steps", "data",
                    "selection")


def _config():
    config, meta = load_training_config(CONFIG_PATH)
    fields = validate_fields(config, consumed=DECODER_CONSUMED, metadata=DECODER_METADATA,
                             required=DECODER_CONSUMED)
    if not isinstance(config["loss_weights"], dict) or set(config["loss_weights"]) != set(LOSS):
        raise ValueError("Target Decoder loss_weights fields differ")
    if any(not isinstance(v, (int, float)) or v < 0 for v in config["loss_weights"].values()):
        raise ValueError("Target Decoder loss_weights must be non-negative")
    if (type(config["seed"]) is not int or type(config["checkpoint_step"]) is not int
            or config["checkpoint_step"] < 1 or config["gradient_clip"] <= 0
            or config["training_clearance_margin_m"] <= 0
            or config["second_palm_ceiling_mm"] <= 0):
        raise ValueError("Target Decoder scalar config fields invalid")
    return config, {"meta": meta, **fields}


class DecoderResources:
    def __init__(self, body, contact, mesh, asset, rail_box, rail_margin, forward_config, palm_ceiling):
        self.body = body
        self.contact = contact
        self.meshes = {"armchair_high": mesh}
        self.assets = {"armchair_high": asset}
        self.rail_box = rail_box
        self.rail_margin = rail_margin
        self.forward_config = forward_config
        self.palm_ceiling = palm_ceiling


def _setup(training_config):
    saved, identity = load_checkpoint("decoder_30")
    if saved.get("step") != training_config["checkpoint_step"]:
        raise ValueError("Frozen decoder checkpoint step disagrees with training config")
    body = BodyModel(asset_path("smplx_neutral"))
    config = read(asset_path("unified.config"))
    regions = read(asset_path("unified.palm_regions"))
    asset = read(FURNITURE)
    contact_infer = __import__(
        "azimuth.prediction.unified._core.upper_surface", fromlist=["UpperSurfaceContact"]
    ).UpperSurfaceContact(body, regions)
    contact_train = TrainingUpperSurfaceContact(body, regions)
    rail_box = RailBoxSDF(body, contact_infer)
    gate = SharedGate(body, regions, asset_path("unified.gate_240"))
    thigh_faces = {side: torch.as_tensor(gate.geometry.surfaces.thigh[side])
                   for side in ("left", "right")}
    ids = torch.cat([contact_infer.extra_indices, rail_box.extra_indices,
                     *[faces.flatten() for faces in thigh_faces.values()]]).unique(sorted=True)
    mesh = MeshTraining(body, asset, representative_count=144, extra_indices=ids.tolist())
    configure_rail_mesh(mesh, asset)
    decoder = ForwardRailTargets(body, contact_infer, regions, **config["decoder"])
    for side, faces in thigh_faces.items():
        setattr(decoder, f"{side}_thigh", faces)
    decoder.load_state_dict(saved["decoder"], strict=True)
    decoder.eval()
    resources = DecoderResources(
        body, contact_train, mesh, asset, rail_box,
        rail_margin=training_config["training_clearance_margin_m"],
        forward_config=config["decoder"],
        palm_ceiling=training_config["second_palm_ceiling_mm"] / 1000.,
    )
    return decoder, resources, saved, identity


def inspect():
    training_config, config_info = _config()
    decoder, resources, saved, identity = _setup(training_config)
    return {
        "stage": "inspect",
        "checkpoint": identity,
        "config": config_info,
        "step": saved.get("step"),
        "model_class": f"{ForwardRailTargets.__module__}.{ForwardRailTargets.__qualname__}",
        "shared_inference_class": "azimuth.prediction.unified._core.forward_rail.ForwardRailTargets",
        "model": parameter_summary(decoder),
        "loss_weights": training_config["loss_weights"],
        "loss_weights_default_constant": LOSS,
        "frozen_joint_ids": FROZEN,
        "frozen_backbone": "regress900.pt",
        "shared_components": ["ForwardRailTargets", "RailBoxSDF", "MirrorGateInference"],
        "optimizer_steps": 0,
        "updated": False,
    }


def dry_run():
    training_config, config_info = _config()
    decoder, resources, saved, identity = _setup(training_config)
    asset = resources.assets["armchair_high"]
    mesh = resources.meshes["armchair_high"]
    body = resources.body
    torch.manual_seed(training_config["seed"])
    pose = torch.zeros(1, 55, 3)
    translation = torch.zeros(1, 3)
    supports = contact_geometry_inputs(asset, 1, "cpu")[2]
    rails = supports[0, 6:].reshape(2, 6)
    state = torch.tensor([[0, 0]], dtype=torch.long)
    with torch.no_grad():
        thigh = decoder.thigh_cue(pose, translation, mesh, torch.zeros(1, 2, 2))[0][None]
        reference_surface = mesh.vertices(pose, translation).detach()
        reference_joints, _ = decoder.frames(pose, translation)
    entry = {
        "item": {
            "row": SimpleNamespace(furniture="armchair_high"),
            "surface": reference_surface[0], "pose": pose[0], "translation": translation[0],
        },
        "pose": pose[0], "translation": translation[0], "rails": rails, "state": state[0],
        "measured": torch.zeros(2, 4, 3), "quality": torch.zeros(2, 4),
        "normal": torch.zeros(2, 3), "normal_quality": torch.zeros(2),
        "thigh": thigh[0],
    }
    decoder.train()
    for p in decoder.parameters():
        p.requires_grad_(True)
    before = {name: value.detach().clone() for name, value in decoder.named_parameters()}
    before_hash = state_hash(decoder.state_dict())
    decoder.zero_grad(set_to_none=True)
    generator = torch.Generator().manual_seed(training_config["seed"] + 1)
    loss, parts = training_loss(decoder, resources, [entry], generator,
                                loss_weights=training_config["loss_weights"])
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(decoder.parameters(),
                                                    training_config["gradient_clip"],
                                                    error_if_nonfinite=True)
    gradients = {
        name: {"finite": bool(p.grad is not None and torch.isfinite(p.grad).all()),
               "norm": float(p.grad.norm()) if p.grad is not None else None}
        for name, p in decoder.named_parameters()
    }
    unchanged = all(torch.equal(value, before[name]) for name, value in decoder.named_parameters())
    frozen_body_gradients = []
    return {
        "stage": "dry-run",
        "checkpoint": identity,
        "config": config_info,
        "step": saved.get("step"),
        "optimizer_steps": 0,
        "updated": False,
        "parameters_unchanged": unchanged,
        "parameter_state_unchanged": state_hash(decoder.state_dict()) == before_hash,
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "gradients": gradients,
        "parts": {key: float(value.detach()) for key, value in parts.items()
                  if isinstance(value, torch.Tensor)},
        "fixture": "single deterministic rail-state batch from armchair_high CAD; zeros pose; synthetic reference",
        "shared_model_class": f"{ForwardRailTargets.__module__}.{ForwardRailTargets.__qualname__}",
        "frozen_backbone": "regress900.pt",
        "frozen_body_joints": FROZEN,
        "loss_terms": list(LOSS),
    }


def evaluate():
    training_config, config_info = _config()
    decoder, resources, saved, identity = _setup(training_config)
    asset = resources.assets["armchair_high"]
    mesh = resources.meshes["armchair_high"]
    pose = torch.zeros(1, 55, 3)
    translation = torch.zeros(1, 3)
    with torch.inference_mode():
        thigh = decoder.thigh_cue(pose, translation, mesh, torch.zeros(1, 2, 2))[0][None]
        supports = contact_geometry_inputs(asset, 1, "cpu")[2]
        rails = supports[0, 6:].reshape(2, 6)[None]
        out, trace = decoder(pose, translation, rails, torch.tensor([[0, 0]]),
                             torch.zeros(1, 2, 4, 3), torch.zeros(1, 2, 4),
                             torch.zeros(1, 2, 3), torch.zeros(1, 2), thigh, mesh)
        frozen_equal = bool(torch.equal(out[:, FROZEN], pose[:, FROZEN]))
    return {
        "stage": "evaluate",
        "evaluation_scope": "single shared-decoder forward smoke; historical 48-group development scoring not re-run in Course-2 (TS)",
        "checkpoint": identity,
        "config": config_info,
        "step": saved.get("step"),
        "frozen_body_preserved": frozen_equal,
        "output_shape": list(out.shape),
        "trace_keys": sorted(trace),
        "active": trace["active"].tolist(),
        "optimizer_steps": 0,
        "updated": False,
        "historical_data_scale": {"train_rows": 96, "dev_rows": 48, "old_dev_rows": 123},
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=False)
    parser.add_argument("--rail-inputs", type=Path)
    parser.add_argument("--rail-candidate", type=Path)
    parser.add_argument("--allow-last", action="store_true")
    group.add_argument("--forward-rail", choices=("draft","prepare","freeze","diagnose","attest",
                                                 "score-existing","short","formal","recovery","evaluate"),
                       help="SDF step150 continuation, independent of Course-6 --fit")
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--prepare-data", action="store_true",
                       help="build/validate the real Course-6 train/development decoder dataset cache")
    group.add_argument("--fit", action="store_true",
                       help="run real Course-6 ForwardRailTargets.mapping fine-tuning")
    parser.add_argument("--arm", choices=("B", "C"), help="Course-6 training arm (B original loss, C + arm-torso loss)")
    parser.add_argument("--output", type=Path, help="new project-internal experiment output directory")
    parser.add_argument("--config", type=Path, default=None,
                        help="Course-6 finetune YAML (default configs/training/decoder_finetune_course6.yaml)")
    parser.add_argument("--dataset-cache", type=Path, help="shared real dataset cache path")
    parser.add_argument("--steps", type=int, default=None, help="override total training steps (short run)")
    parser.add_argument("--resume", type=Path, default=None, help="resume from Course-6 training checkpoint")
    parser.add_argument("--protocol", type=Path, default=None, help="frozen protocol_course6.json path")
    parser.add_argument("--no-hash-verify", action="store_true", help="skip manifest image/pose hash validation")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="explicit root resolving manifest row paths (env AZIMUTH_COURSE_DATA_ROOT)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="explicit training manifest JSON (env AZIMUTH_COURSE_TRAIN_MANIFEST)")
    parser.add_argument("--evidence-train", type=Path, default=None,
                        help="explicit train evidence cache (env AZIMUTH_COURSE_TRAIN_EVIDENCE)")
    parser.add_argument("--evidence-validation", type=Path, default=None,
                        help="explicit validation evidence cache (env AZIMUTH_COURSE_VALIDATION_EVIDENCE)")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    if ((args.allow_last or args.rail_inputs) and args.forward_rail != "draft"
            or bool(args.rail_candidate) != (args.forward_rail == "score-existing")):
        parser.error("Rail inputs and --allow-last require draft, --rail-candidate requires score-existing")
    if args.forward_rail:
        from training.decoder_reproduction import run
        if not args.protocol or args.steps or args.arm or args.resume or args.no_hash_verify or args.config:
            parser.error("Use --forward-rail PHASE --protocol FILE with the frozen recipe")
        return run(args.forward_rail, args.protocol, _config()[0], manifest=args.rail_inputs,
                   candidate=args.rail_candidate, allow_last=args.allow_last)
    if args.prepare_data:
        if args.output is None:
            parser.error("--prepare-data requires --output")
        from training.decoder_finetune import (
            _prepare_or_load_dataset, build_resources, read_finetune_config,
        )
        from azimuth.core.assets import configure_asset_root
        configure_asset_root(None)
        config, config_info = read_finetune_config(args.config)
        paths = default_data_paths(data_root=args.data_root, manifest_path=args.manifest,
                                   evidence_train_path=args.evidence_train,
                                   evidence_validation_path=args.evidence_validation)
        model = UnifiedV1()
        rows = load_manifest_rows("train", manifest_path=paths["manifest"],
                                  data_root=paths["root"], verify_hashes=False) + load_manifest_rows(
            "validation", manifest_path=paths["manifest"], data_root=paths["root"], verify_hashes=False)
        resources = build_resources(model, rows, config, data_root=paths["root"])
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        cache = Path(args.dataset_cache or (output / "work/dataset_cache.pt")).resolve()
        train_entries, dev_entries, info = _prepare_or_load_dataset(
            model, resources, config, cache, verify_hashes=not args.no_hash_verify,
            data_root=paths["root"], manifest_path=paths["manifest"],
            evidence_train_path=paths["evidence_train"],
            evidence_validation_path=paths["evidence_validation"])
        result = {
            "stage": "prepare-data", "config": config_info, "dataset": info,
            "train_entries": len(train_entries), "development_entries": len(dev_entries),
            "train_unique_uids": len({e["item"]["row"].uid for e in train_entries}),
            "development_unique_uids": len({e["item"]["row"].uid for e in dev_entries}),
            "train_unique_poses": len({e["item"]["row"].pose_sha256 for e in train_entries}),
            "development_unique_poses": len({e["item"]["row"].pose_sha256 for e in dev_entries}),
            "train_families": sorted({e["item"]["row"].family for e in train_entries}),
            "development_families": sorted({e["item"]["row"].family for e in dev_entries}),
            "state_true_train": {
                "rail": sum(1 for e in train_entries if 0 in e["state"].tolist()),
                "thigh": sum(1 for e in train_entries if 1 in e["state"].tolist()),
                "hover": sum(1 for e in train_entries if e["state"].tolist() == [2, 2]),
            },
            "state_gate_train": {
                "rail": sum(1 for e in train_entries if 0 in e["state_gate"].tolist()),
                "thigh": sum(1 for e in train_entries if 1 in e["state_gate"].tolist()),
                "free": sum(1 for e in train_entries if e["state_gate"].tolist() == [2, 2]),
            },
            "state_gate_validation": {
                "rail": sum(1 for e in dev_entries if 0 in e["state_gate"].tolist()),
                "thigh": sum(1 for e in dev_entries if 1 in e["state_gate"].tolist()),
                "free": sum(1 for e in dev_entries if e["state_gate"].tolist() == [2, 2]),
            },
        }
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.fit:
        if args.arm is None or args.output is None:
            parser.error("--fit requires --arm B|C and --output")
        from training.decoder_finetune import fit
        summary = fit(args.arm, args.output, config_path=args.config,
                      dataset_cache=args.dataset_cache, steps=args.steps,
                      resume=args.resume, protocol_path=args.protocol,
                      verify_hashes=not args.no_hash_verify,
                      data_root=args.data_root, manifest_path=args.manifest,
                      evidence_train_path=args.evidence_train,
                      evidence_validation_path=args.evidence_validation)
        print(json.dumps({
            "stage": "fit", "arm": summary["arm"], "target_steps": summary["target_steps"],
            "optimizer_steps": summary["optimizer_steps"],
            "initial_mapping_parameter_sha256": summary["initial_mapping_parameter_sha256"],
            "final_mapping_parameter_sha256": summary["final_mapping_parameter_sha256"],
            "mapping_parameter_changed": summary["mapping_parameter_changed"],
            "frozen_parameters_unchanged": summary["frozen_parameters_unchanged"],
            "elapsed_s": summary["elapsed_s"], "checkpoints": summary["checkpoints"],
        }, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if not (args.inspect or args.dry_run or args.evaluate):
        parser.error("provide one of --inspect, --dry-run, --evaluate, --prepare-data or --fit")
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
