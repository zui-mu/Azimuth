"""Opt-in CUDA runtime for the sealed P9A-v2 geometry probe."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .body import ShapeBodyModel, save_shape_pose
from .p9a_diff_retarget import (
    FIT, VARIANTS, _axis_angle, _load_input as _load_v1_input, _load_sdf, _multiply, _quat, _sha,
    install_intent_read_guard, planted_seed,
)
from .p9a_v2_angles import frozen_lean_deg
from .p9a_v2_energy import Energy, LOSS, METRICS, SITE_METRICS, lr_at_step, merge_coincident_roles
from .p9a_v2_proxy import make_proxy


INPUT_SHAPES = dict(q=(55, 3), t=(3,), betas=(10,), K=(3, 3, 3), R=(3, 3, 3),
                    camera_t=(3, 3), uv=(3, 55, 2), confidence=(3, 55))
WARM_SHAPES = dict(warm_q=(55, 3), warm_t=(3,))
PLANE_FIELDS = ("plane_origin", "plane_normal", "plane_tangents", "plane_uv_limits",
                "plane_contact_mask", "plane_is_ground")
READOUT = ("step", "stage", "stage_energy", "common_energy", *LOSS, *METRICS,
           "root_tx_m", "root_ty_m", "root_tz_m", "adam_lr")
PROXY_FIELDS = ("peak_m", "excess_m", "count")


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _float_field(archive, name, shape, mask=None):
    value = archive[name]
    if value.shape != shape or value.dtype.kind not in "iuf":
        raise ValueError(f"Expected numeric {name}{shape}.")
    if mask is not None:
        value = np.where(mask, value, 0)
    result = value.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite field {name}.")
    return result


def _flag_field(archive, name, shape):
    value = archive[name]
    if value.shape != shape or value.dtype.kind not in "bui" or not np.isin(value, (0, 1)).all():
        raise ValueError(f"Expected boolean {name}{shape}.")
    return value.astype(bool)


def _check_plane_packet(inputs, tolerance):
    normals, tangent = inputs["plane_normal"], inputs["plane_tangents"]
    frame = np.concatenate((normals[:, None], tangent), axis=1)
    if not np.allclose(frame @ frame.transpose(0, 2, 1), np.eye(3), rtol=0, atol=tolerance):
        raise ValueError("Contact planes must use orthonormal frame rows.")
    ground = inputs["plane_is_ground"]
    z = inputs["plane_origin"][ground, 2]
    if (not len(z) or np.ptp(z) > tolerance or
            not np.allclose(normals[ground], [0., 0., 1.], rtol=0, atol=tolerance)):
        raise ValueError("Ground rows must describe the same explicit horizontal +Z plane.")
    edges = inputs["plane_uv_limits"]
    lengths = np.linalg.norm(edges[..., :2], axis=-1)
    active = lengths > 0
    if (not np.allclose(lengths[active], 1, rtol=0, atol=tolerance) or
            np.any(edges[~active] != 0) or np.any(active[ground])):
        raise ValueError("Polygon edges must be metric halfspaces and ground must be unbounded.")
    for rows, used in zip(edges[~ground], active[~ground], strict=True):
        a = rows[used]
        angles = np.sort(np.arctan2(a[:, 1], a[:, 0]))
        if len(a) < 3 or np.diff(np.r_[angles, angles[0] + 2*np.pi]).max() >= np.pi:
            raise ValueError("A finite non-ground patch must bound its projection on all sides.")
        i, j = np.triu_indices(len(a), 1)
        matrices = np.stack((a[i, :2], a[j, :2]), axis=1)
        viable = np.abs(np.linalg.det(matrices)) > tolerance
        if not viable.any():
            raise ValueError("Degenerate finite contact polygon.")
        rhs = -np.column_stack((a[i, 2], a[j, 2]))[viable, :, None]
        intersections = np.linalg.solve(matrices[viable], rhs)[..., 0]
        if not ((intersections @ a[:, :2].T + a[:, 2]) >= -tolerance).all(-1).any():
            raise ValueError("Infeasible contact polygon.")


def load_input(path, tolerance, planes=None):
    """Load exactly the numeric pose-observation-plane packet."""
    if planes is None:
        with np.load(path, allow_pickle=False) as packet:
            archive = dict(packet)
    else:
        legacy = _load_v1_input(path)
        archive = {key: legacy[key] for key in (*INPUT_SHAPES, *WARM_SHAPES, "loo_reliability")
                   if key in legacy}
        with np.load(planes, allow_pickle=False) as packet:
            if set(packet.files) - {*PLANE_FIELDS, "plane_is_support"}:
                raise ValueError("The separate plane packet contains unexpected fields.")
            archive.update(packet)
    return _runtime_packet(archive, tolerance)


def _runtime_packet(archive, tolerance):
    fields = set(archive)
    expected = {*INPUT_SHAPES, *PLANE_FIELDS, "loo_reliability"}
    optional = {*WARM_SHAPES, "plane_is_support"}
    if not expected <= fields or fields - expected - optional:
        raise ValueError("Input violates the closed P9A-v2 runtime contract.")
    warm = fields & WARM_SHAPES.keys()
    if warm and warm != WARM_SHAPES.keys():
        raise ValueError("A warm pose needs both warm_q and warm_t.")
    n = len(archive["plane_origin"])
    shape = archive["plane_uv_limits"].shape
    if len(shape) != 3 or shape[0] != n or shape[1] < 1 or shape[2] != 3 or n < 1:
        raise ValueError("Expected [N,K,3] finite domain packet.")
    confidence = _float_field(archive, "confidence", (3, 55))
    input_shapes = dict(INPUT_SHAPES, plane_origin=(n, 3), plane_normal=(n, 3),
                        plane_tangents=(n, 2, 3), plane_uv_limits=shape)
    if warm:
        input_shapes.update(WARM_SHAPES)
    reliability = archive["loo_reliability"].shape
    if reliability not in ((55,), (3, 55)):
        raise ValueError("Expected [55] or [3,55] LOO weights.")
    input_shapes["loo_reliability"] = reliability
    inputs = {key: _float_field(archive, key, dims, confidence[..., None] > 0 if key == "uv" else None)
              for key, dims in input_shapes.items()}
    for key in ("confidence", "loo_reliability"):
        if np.any((inputs[key] < 0) | (inputs[key] > 1)):
            raise ValueError(f"Expected {key} in [0,1].")
    inputs["plane_contact_mask"] = _flag_field(archive, "plane_contact_mask", (n, 10475))
    inputs["plane_is_ground"] = _flag_field(archive, "plane_is_ground", (n,))
    inputs["plane_is_support"] = (_flag_field(archive, "plane_is_support", (n,))
                                  if "plane_is_support" in fields else inputs["plane_contact_mask"].any(-1))
    _check_plane_packet(inputs, tolerance)
    return inputs


def build_energy(body, sdf, inputs, config, variant):
    """Share the exact forward energy between preflight and the optimizer."""
    p = config["v2"]
    names = ("origin", "normal", "tangents", "uv_limits", "contact_mask", "is_ground")
    roles = merge_coincident_roles(*(inputs["plane_" + key] for key in names),
                                   p["planes"]["numeric_frame_tolerance"])
    proxy = make_proxy(body, {"proxy": p["proxy"]},
                       runtime_calibration=p["proxy"].get("calibration_m"))
    return Energy(inputs, body, sdf, config, variant, proxy, frozen_lean_deg, roles)


@torch.no_grad()
def build_starts(body, inputs, config, warm=False, warm_only=False):
    opt, p = config["optimization"], config["v2"]["planes"]
    q, t = inputs["q"].clone(), inputs["t"]
    q[22, 0].clamp_(min=math.radians(opt["jaw_min_open_deg"]))
    q[25:] *= opt["neutral_hand_scale"]
    _, joints = body(q, t, mesh=False)
    is_ground = inputs["plane_is_ground"]
    declared = inputs["plane_contact_mask"].any(-1)
    anchors = inputs["plane_origin"][declared & ~is_ground, :2]
    hip_lr = joints[2, :2] - joints[1, :2]
    away = torch.stack((hip_lr[1], -hip_lr[0]))
    if len(anchors):
        displacement = joints[0, :2] - anchors.mean(0)
        away = torch.where(torch.linalg.vector_norm(displacement) > 1e-6, displacement, away)
    fallback = joints.new_tensor(opt["world_back_fallback_xy"])
    away = F.normalize(torch.where(torch.linalg.vector_norm(away) > 1e-6, away, fallback), dim=0)
    ground_masks = inputs["plane_contact_mask"][is_ground & declared]
    ids = tuple(mask.nonzero(as_tuple=True)[0] for mask in ground_masks)
    support_count = len(ids)
    dz = inputs["plane_origin"][is_ground, 2][0]
    shift = torch.stack((dz*0, dz*0, dz)) @ body.model_to_chair
    alignment = dict(declared_ground_groups=support_count, ground_height_m=dz.item())
    starts = []
    if not warm_only:
        if ids:
            soles = ids if support_count == 2 else torch.cat(ids).unique()
            q0, t0, proof = planted_seed(
                body, q, t-shift, soles, 0., opt["ground_seed_target_m"], back_xy=away,
                projection=config["ground_projection"], sole_window=p["ground_floor_hi_m"],
                return_receipt=True,
            )
            t0 = t0 + shift
            minima = [body(q0, t0)[0][i, 2].min().item()-dz.item() for i in ids]
            alignment.update(proof, grounded_sole_min_z_m=minima)
            tol = config["selection"]["interior_tolerance_m"]
            alignment["has_grounded_roles"] = all(-tol <= m <= p["ground_floor_hi_m"] + tol for m in minima)
            if not alignment["has_grounded_roles"]:
                raise ValueError(f"No common grounded initialization: {json.dumps(alignment)}")
        else:
            q0, t0 = q, t
            alignment["has_grounded_roles"] = None
        for index, back in enumerate(opt["seed_back_m"]):
            delta = torch.cat((back * away, t.new_zeros(1))) @ body.model_to_chair
            starts.append((f"seed_{index}", q0, t0+delta, t0, dict(alignment, rigid_back_m=back)))
    if warm or warm_only:
        if "warm_q" not in inputs:
            raise ValueError("The diagnostic warm pose is missing.")
        qw, tw = inputs["warm_q"].clone(), inputs["warm_t"]
        qw[22, 0].clamp_(min=math.radians(opt["jaw_min_open_deg"]))
        qw[25:] *= opt["neutral_hand_scale"]
        starts.append(("seed_warm_p8a_fixed", qw, tw, tw, dict(own_root_box_center=True)))
    return starts, away, alignment


def _pose_hash(q, t):
    data = np.asarray(q, dtype="<f4").tobytes() + np.asarray(t, dtype="<f4").tobytes()
    return hashlib.sha256(data).hexdigest()


def _spec_weights(config, ref):
    return tuple(ref.new_tensor([config["weights"][phase][name] for name in LOSS])
                 for phase in ("stage1", "stage2"))


def _optimize(body, energy, start, config, path, betas):
    _, q0, t0, center, _ = start
    opt = config["optimization"]
    schedule = config["v2"]["schedule"]
    mat = body.model_to_chair
    root_box = q0.new_tensor(opt["root_box_m"])
    start_world = (t0 - center) @ mat.T
    if bool((start_world.abs() >= root_box).any()):
        raise ValueError("Seed is outside its shared root box.")
    root = torch.nn.Parameter(torch.atanh(start_world / root_box))
    rotation = torch.nn.Parameter(q0.new_zeros((len(FIT), 3)))
    rest = _quat(q0[list(FIT)])
    cap = math.radians(opt["pose_update_cap_deg"])
    adam = torch.optim.Adam((root, rotation), lr=schedule["lr_high"],
                            betas=opt["adam_betas"], eps=opt["adam_eps"], foreach=False, fused=False)
    count = opt["steps"]
    common_weights = _spec_weights(config, q0)
    trace, site_trace, proxy_trace = [], [], []
    phase = {}
    torch.cuda.synchronize()
    tick = perf_counter()
    for index in range(count + 1):
        late = index >= opt["stage_switch_step"]
        final = index == count
        if index == opt["stage_switch_step"]:
            torch.cuda.synchronize()
            phase["stage1_seconds"] = perf_counter() - tick
            tick = perf_counter()
        lr = lr_at_step(min(index, count-1), count, schedule["lr_high"], schedule["lr_low"])
        adam.param_groups[0]["lr"] = lr
        with torch.set_grad_enabled(not final):
            norm = torch.sqrt(rotation.square().sum(-1, keepdim=True) + 1e-12)
            increment = rotation * (cap * torch.tanh(norm / cap) / norm)
            q = q0.clone()
            q[list(FIT)] = _axis_angle(_multiply(rest, _quat(increment)))
            t = center + (root_box * torch.tanh(root)) @ mat
            vertices, joints = body(q, t)
            losses, metrics, site, proxy = energy(q, vertices, joints, increment)
            cost = losses @ common_weights[int(late)]
            common = losses.detach() @ common_weights[1]
        if index % config["trace"]["stride"] == 0 or final:
            trace.append(torch.cat((q.new_tensor([index, 1 + late]), cost.detach()[None],
                                    common[None], losses.detach(), metrics, t.detach() @ mat.T,
                                    q.new_tensor([lr]))))
            site_trace.append(site)
            proxy_trace.append(proxy)
        if not final:
            adam.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_((root, rotation), opt["gradient_clip"], error_if_nonfinite=True)
            adam.step()
    torch.cuda.synchronize()
    phase["stage2_seconds"] = perf_counter() - tick
    curve = torch.stack(trace).cpu().numpy()
    site_curve = torch.stack(site_trace).cpu().numpy()
    proxy_curve = torch.stack(proxy_trace).cpu().numpy()
    if not all(np.isfinite(a).all() for a in (curve, site_curve, proxy_curve)):
        raise RuntimeError("P9A-v2 found nonfinite energy/telemetry.")
    q_np, t_np = q.cpu().numpy(), t.cpu().numpy()
    save_shape_pose(path, q_np, t_np, betas)
    diagnostic = dict(zip(METRICS, metrics.tolist()))
    diagnostic.update(
        terminal_eligible=diagnostic["out_of_grid_vertices"] == 0,
        ever_out_of_grid=bool((curve[:, READOUT.index("out_of_grid_vertices")] > 0).any()),
    )
    terms = dict(zip(LOSS, losses.tolist()))
    row = dict(
        status="completed", file=path.name, sha256=_sha(path), pose_sha256=_pose_hash(q_np, t_np),
        energy=common.item(), self_proxy=terms["self"], loss_terms=terms, metrics=diagnostic,
        site_metrics=[dict(zip(SITE_METRICS, values)) for values in site.tolist()],
        steps=count, timing=phase,
    )
    return (curve, site_curve, proxy_curve), row


def blind_rank(seed_rows, penetration_epsilon):
    """Rank by geometry tier, common terminal objective, worst penetration and stable ID."""
    keys = []
    for name, row in seed_rows.items():
        if name.startswith("seed_warm") or row["status"] != "completed":
            continue
        metrics = row["metrics"]
        if not metrics["terminal_eligible"]:
            continue
        depth = max(metrics["ground_penetration_m"], metrics["max_cad_vertex_penetration_m"])
        keys.append((depth > penetration_epsilon, row["energy"], depth, name))
    return [key[-1] for key in sorted(keys)]


def _set_deterministic_cuda():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _verify_gate(path, protocol_hash, assets, digests):
    gate = json.loads(path.read_text(encoding="utf-8-sig"))
    if gate.get("passed") is not True or gate.get("protocol_sha256") != protocol_hash:
        raise ValueError("Optimization requires a passed preflight matching the locked protocol.")
    for key in ("model_sha256", "sdf_sha256"):
        if digests[key] != assets[key]:
            raise ValueError(f"Locked asset mismatch: {key}.")
    if digests["planes_sha256"] is None:
        eligible = digests["input_sha256"] in assets["shape_inputs_sha256"].values()
    else:
        by_case = assets["shape_planes_sha256"]
        eligible = any(digests["input_sha256"] == sha and digests["planes_sha256"] == by_case.get(name)
                       for name, sha in assets["v1_shape_inputs_sha256"].items())
    if not eligible:
        raise ValueError("The runtime input and its paired planes are outside the lock.")


def _forward_report(body, energy, inp):
    with torch.no_grad():
        q, t = inp["q"], inp["t"]
        vertices, joints = body(q, t)
        losses, metrics, sites, proxy = energy(q, vertices, joints, q.new_zeros((len(FIT), 3)))
    return dict(loss_terms=dict(zip(LOSS, losses.tolist())), metrics=dict(zip(METRICS, metrics.tolist())),
                site_metrics=[dict(zip(SITE_METRICS, row)) for row in sites.tolist()],
                proxy_by_region={name: dict(zip(PROXY_FIELDS, row))
                                 for name, row in zip(energy.proxy.regions, proxy.tolist(), strict=True)})


def run(args):
    tic = perf_counter()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
    protocol_hash = _sha(args.protocol)
    digest = dict(model_sha256=_sha(args.model), sdf_sha256=_sha(args.sdf),
                  input_sha256=_sha(args.input),
                  planes_sha256=_sha(args.planes) if args.planes is not None else None)
    if not args.forward_only:
        gate_path = args.preflight or args.protocol.with_name("optimization-gate.json")
        _verify_gate(gate_path, protocol_hash, protocol["assets"], digest)
    config = protocol["gpu"]
    opt = config["optimization"]
    if len(opt["seed_back_m"]) != 4 or not 0 < opt["stage_switch_step"] < opt["steps"]:
        raise ValueError("Expected two optimization phases and four pure starts.")
    _set_deterministic_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("P9A-v2 requires CUDA.")
    device = torch.device("cuda")
    p = config["v2"]["planes"]
    inputs = load_input(args.input, p["numeric_frame_tolerance"], args.planes)
    body = ShapeBodyModel(args.model, inputs["betas"]).to(device)
    inp = {key: torch.as_tensor(value, device=device) for key, value in inputs.items()}
    sdf, cad_sha = _load_sdf(args.sdf, config["geometry"]["expected_voxel_m"], device)
    energy = build_energy(body, sdf, inp, config, args.variant)
    args.output.mkdir(parents=True, exist_ok=False)
    common = dict(protocol_sha256=protocol_hash, variant=args.variant, cad_sha256=cad_sha,
                  **digest, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  sdf_range_m=[sdf[1].tolist(), sdf[2].tolist()])
    if args.forward_only:
        result = dict(common, **_forward_report(body, energy, inp), mode="forward_only")
        _json(args.output / "forward.json", result)
        return result
    starts, away, alignment = build_starts(body, inp, config, args.warm, args.warm_only)
    timing = dict(load_and_prepare_seconds=perf_counter()-tic, pure_k4_seconds=0., warm_seconds=0.)
    seeds, traces = {}, {}
    for start in starts:
        seed_id, _, _, center, support = start
        seed_tic = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            telemetry, seed = _optimize(body, energy, start, config, args.output / f"{seed_id}.npz",
                                        inputs["betas"])
            traces[seed_id] = telemetry[0]
            traces[f"{seed_id}_sites"] = telemetry[1]
            traces[f"{seed_id}_self"] = telemetry[2]
        except RuntimeError as error:
            seed = dict(status="error", error=str(error))
        elapsed = perf_counter()-seed_tic
        seed.setdefault("timing", {})["total_seconds"] = elapsed
        seed["seed_grounding"] = support
        seed["root_box_center_native_m"] = center.tolist()
        seed["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        bucket = "warm_seconds" if seed_id.startswith("seed_warm") else "pure_k4_seconds"
        timing[bucket] += elapsed
        seeds[seed_id] = seed
        print(f"{seed_id}: {seed['status']} ({elapsed:.2f} s)", flush=True)
    ranked = blind_rank(seeds, config["v2"]["selection"]["penetration_epsilon_m"])
    selected = ranked[0] if ranked else None
    path = args.output / "trace.npz"
    np.savez(path, columns=np.asarray(READOUT), site_columns=np.asarray(SITE_METRICS),
             proxy_columns=np.asarray(PROXY_FIELDS), proxy_regions=np.asarray(energy.proxy.regions), **traces)
    result = dict(common, selected_id=selected, selected_sha256=seeds[selected]["sha256"] if selected else None,
                  selected_pose_sha256=seeds[selected]["pose_sha256"] if selected else None,
                  ranked_ids=ranked, seeds=seeds, initial_back_direction_xy=away.tolist(),
                  raw_ground_alignment=alignment, timing=timing,
                  trace=dict(file=path.name, sha256=_sha(path), columns=READOUT))
    timing["total_wall_seconds"] = perf_counter() - tic
    _json(args.output / "sealed.json", result)
    return result


def main():
    install_intent_read_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("input", "sdf", "model", "protocol", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--planes", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    optional = parser.add_mutually_exclusive_group()
    optional.add_argument("--warm", action="store_true")
    optional.add_argument("--warm-only", action="store_true")
    optional.add_argument("--forward-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
