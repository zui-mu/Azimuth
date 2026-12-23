"""Explicit forward-rail inputs. The old split contributes guard statistics only."""
from collections import Counter
from types import SimpleNamespace

import torch

from azimuth.core.assets import asset_path
from azimuth.prediction.unified.runtime import SDF_SHA as INIT_SHA, UnifiedV1, _file_sha256 as digest
from azimuth.prediction.unified._core.upper_model import UpperPose
from azimuth.prediction.unified._core.contact_data import read
from azimuth.prediction.unified._core.mesh_training import MeshTraining
from training.datasets.target_decoder_dataset import (
    default_data_paths, load_manifest_rows, verify_split_separation, prepare_entries,
    serialize_entries, deserialize_entries, load_evidence_cache)
from training.losses.pose_regression_loss import TrainingUpperSurfaceContact
from training.models.target_decoder import ForwardRailTargets, RailBoxSDF, configure_rail_mesh



def resources(cfg, init, rows, root):
    if digest(init) != INIT_SHA:
        raise ValueError("Expected SDF predecessor step 150")
    state = torch.load(init, map_location="cpu", weights_only=True)
    if state["step"] != 150:
        raise ValueError("Invalid predecessor")
    # Frozen front-end only. Isolate its construction from the historical RNG.
    with torch.random.fork_rng(devices=[]):
        net = UnifiedV1().eval().requires_grad_(False)
    body, regions = net.body, net.regions
    contact = TrainingUpperSurfaceContact(body, regions)
    # MirrorResources uses the union of every annotated forearm face.
    from training.evaluation.regression_dev import face_regions
    regions_by_face = face_regions(body)
    extra = [torch.as_tensor(net.mesh_indices)]
    for key in ("left_forearm", "right_forearm"):
        ids = torch.as_tensor(regions_by_face[key]).unique(sorted=True)
        setattr(contact, key, ids)
        extra.append(ids)
    indices = torch.cat(extra).unique(sorted=True).tolist()
    assets = {key: read(root / key) for key in dict.fromkeys(r.furniture for r in rows)}
    meshes = {}
    for key, asset in assets.items():
        mesh = MeshTraining(body, asset, representative_count=144, extra_indices=indices)
        configure_rail_mesh(mesh, asset)
        meshes[key] = mesh
    torch.manual_seed(cfg["seed"])
    net.regress = UpperPose(body, net.regress.state_dict()).eval().requires_grad_(False)
    opt = dict(clearance_m=cfg["forward_clearance_mm"]/1000, max_shift_m=cfg["max_shift_mm"]/1000)
    if opt != net.config["decoder"]:
        raise ValueError("Runtime clearance settings differ")
    decoder = ForwardRailTargets(body, contact, regions, **opt)
    for side in ("left", "right"):
        setattr(decoder, f"{side}_thigh", torch.as_tensor(net.gate.geometry.surfaces.thigh[side]))
    decoder.load_state_dict(state["decoder"], strict=True)
    params = dict(decoder.named_parameters())
    if len(params) != 8 or sum(p.numel() for p in params.values()) != 12391 or not all(
            name.startswith("mapping.") and p.requires_grad for name,p in params.items()):
        raise ValueError("Unexpected mapping parameters")
    return net, SimpleNamespace(body=body, regions=regions, assets=assets, meshes=meshes, decoder=decoder,
        contact=contact, rail_box=RailBoxSDF(body, contact), rail_margin=cfg["training_clearance_margin_m"],
        palm_ceiling=cfg["second_palm_ceiling_mm"]/1000)


def prepare(cfg, init, manifest, scope, root, output, *, evidence=(None, None)):
    paths = default_data_paths(data_root=root, manifest_path=manifest,
                               evidence_train_path=evidence[0], evidence_validation_path=evidence[1])
    splits = ("train", "validation")
    rows = [load_manifest_rows(k, manifest_path=manifest, data_root=root) for k in splits]
    identity = dict(overlap=verify_split_separation(*rows), files={})
    net, res = resources(cfg, init, rows[0]+rows[1], root)
    payload = {}
    for part, items in zip(splits, rows):
        stamp = read(scope)["new_"+part]
        path = paths["evidence_"+part]
        if (digest(path) != stamp["evidence"]["sha256"] or
                [r.uid for r in items] != stamp["uids"]):
            raise ValueError("Evidence digest or sampling order changed")
        cache, meta = load_evidence_cache(part, path=path, manifest_path=manifest, data_root=root)
        if set(cache) != {r.uid for r in items}:
            raise ValueError("Evidence roster mismatch")
        for r in items:
            for key in (r.pose,r.mesh,r.furniture,r.checks):
                if key not in identity["files"]:
                    identity["files"][key] = digest(root/key)
        entries = prepare_entries(net, res.decoder, items, cache, res.assets, res.meshes, split=part, data_root=root)
        payload[part] = serialize_entries(entries)
        identity[part] = dict(rows=len(items), unique_poses=len({r.pose_sha256 for r in items}),
            evidence=meta, **{key:dict(Counter(getattr(r,key) for r in items))
                              for key in ("appearance","hand_side","hand_state","furniture","family")})
    torch.save(payload, output)
    return identity


def load(cfg, init, cache, root):
    raw = torch.load(cache, map_location="cpu", weights_only=True)
    train, dev = (deserialize_entries(raw[k]) for k in ("train","validation"))
    net, res = resources(cfg, init, [e["item"]["row"] for e in train+dev], root)
    return res, train, dev
