"""Isolated, unverified P9A proposals from differentiable SMPL-X and a fixed SDF."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .body import ShapeBodyModel, save_shape_pose


VARIANTS = ("loo_weighted_2d", "full_2d_equal", "weak_wrist_2d")
ATLAS = ("left_palm", "right_palm", "left_sole", "right_sole")
SHAPES = dict(q=(55, 3), t=(3,), betas=(10,), K=(3, 3, 3), R=(3, 3, 3),
              camera_t=(3, 3), uv=(3, 55, 2), confidence=(3, 55),
              tabletop_lo_xy=(2,), tabletop_hi_xy=(2,), tabletop_z=())
WARM = dict(warm_q=(55, 3), warm_t=(3,))
BLOCKED = frozenset(("intent.json", "scored.json", "pose-audit.json"))
LOSS = ("cad", "contact", "ground", "sole", "reprojection", "bone",
        "limits", "self", "balance", "pose", "oob")
METRICS = ("lean_deg", "pelvis_z_m", "left_sole_min_z_m", "right_sole_min_z_m",
           "ground_min_z_m", "min_sdf_m", "max_cad_vertex_penetration_m",
           "out_of_grid_vertices", "left_palm_sdf_mean_m", "right_palm_sdf_mean_m",
           "left_palm_sdf_min_m", "right_palm_sdf_min_m",
           "left_palm_window_fraction", "right_palm_window_fraction",
           "left_sole_window_fraction", "right_sole_window_fraction")
COLUMNS = ("step", "stage", "stage_energy", "common_energy", *LOSS, *METRICS,
           "root_tx_m", "root_ty_m", "root_tz_m")
TORSO = (3, 6, 9)
FIT = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19, 20, 21)
BONES = ((1, 16), (2, 17), (16, 17), (1, 2), (16, 18), (17, 19), (18, 20),
         (19, 21), (1, 4), (2, 5), (4, 7), (5, 8), (7, 10), (8, 11))


def install_intent_read_guard():
    """Block opens of scored artifacts in the standalone optimizer process."""
    def deny(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            basename = os.fsdecode(args[0]).replace("\\", "/").rsplit("/", 1)[-1]
            if basename.split(":", 1)[0].casefold() in BLOCKED:
                raise PermissionError(f"P9A optimizer cannot open {basename!r}")

    sys.addaudithook(deny)


def _sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Sdf(torch.autograd.Function):
    """grid_sample forward with an analytic point-only adjoint for a fixed grid."""

    @staticmethod
    def forward(ctx, volume, points, origin, last):
        grid = 2 * (points - origin) / (last - origin) - 1
        ctx.save_for_backward(volume, grid, origin, last)
        return F.grid_sample(volume, grid.reshape(1, -1, 1, 1, 3), mode="bilinear",
                             padding_mode="border", align_corners=True).reshape(points.shape[:-1])

    @staticmethod
    def backward(ctx, upstream):
        volume, grid, origin, last = ctx.saved_tensors
        dims = grid.new_tensor(volume.shape[-3:][::-1])
        index = (grid + 1) * .5 * (dims - 1)
        interior = (index > 0) & (index < dims - 1)
        index = torch.minimum(index.clamp_min(0), dims - 1)
        cell = torch.minimum(index.floor(), dims - 2).long()
        fx, fy, fz = (index - cell).unbind(-1)
        x, y, z = cell.unbind(-1)
        field = volume[0, 0]
        a, b = field[z, y, x], field[z, y, x + 1]
        c, d = field[z, y + 1, x], field[z, y + 1, x + 1]
        e, f = field[z + 1, y, x], field[z + 1, y, x + 1]
        g, h = field[z + 1, y + 1, x], field[z + 1, y + 1, x + 1]
        dx = torch.lerp(torch.lerp(b-a, d-c, fy), torch.lerp(f-e, h-g, fy), fz)
        dy = torch.lerp(torch.lerp(c-a, d-b, fx), torch.lerp(g-e, h-f, fx), fz)
        dz = torch.lerp(torch.lerp(e-a, f-b, fx), torch.lerp(g-c, h-d, fx), fy)
        derivative = torch.stack((dx, dy, dz), -1) * (dims - 1) / (last - origin)
        return None, upstream[..., None] * derivative * interior, None, None


def sample_sdf(volume, points, origin, last):
    """Sample [1,1,D,H,W] at (...,3) world xyz points. All quantities use metres."""
    if volume.ndim != 5 or volume.shape[:2] != (1, 1) or min(volume.shape[-3:]) < 2:
        raise ValueError("SDF must be [1,1,D,H,W] with two or more nodes per axis.")
    if points.shape[-1] != 3 or origin.shape != (3,) or last.shape != (3,):
        raise ValueError("SDF points and bounds must use xyz order.")
    if volume.requires_grad or origin.requires_grad or last.requires_grad:
        raise ValueError("SDF data and bounds must be fixed.")
    return _Sdf.apply(volume, points, origin, last)


def _window(x, low, high):
    return F.relu(low - x).square() + F.relu(x - high).square()


def separated_cad_loss(values, contact_mask, noncontact_margin, contact_window):
    """Return separate mean squared noncontact-margin and contact-window violations."""
    outside = ~contact_mask
    noncontact = F.relu(noncontact_margin - values).square()
    contact = _window(values, 0, contact_window)
    return ((outside * noncontact).sum() / outside.sum().clamp_min(1),
            (contact_mask * contact).sum() / contact_mask.sum().clamp_min(1))


def table_contact_loss(points, values, lo_xy, hi_xy, tabletop_z, contact_window, inset,
                       height_window=None):
    """Per-vertex finite upper tabletop and SDF band violations, in square metres."""
    high = contact_window if height_window is None else height_window
    tangential = _window(points[..., :2], lo_xy + inset, hi_xy - inset).sum(-1)
    upper_side = _window(points[..., 2] - tabletop_z, 0, high)
    return _window(values, 0, contact_window) + tangential + upper_side


def _quat(angles):
    length = torch.linalg.vector_norm(angles, dim=-1, keepdim=True)
    return torch.cat((torch.cos(length / 2), .5 * torch.sinc(length / (2 * torch.pi)) * angles), -1)


def _multiply(a, b):
    w, x = a[..., :1], a[..., 1:]
    v, y = b[..., :1], b[..., 1:]
    return torch.cat((w*v - (x*y).sum(-1, keepdim=True), w*y + v*x + torch.cross(x, y, dim=-1)), -1)


def _axis_angle(quat):
    quat = quat * torch.where(quat[..., :1] < 0, -1., 1.)
    vec = quat[..., 1:]
    angle = 2 * torch.atan2(torch.linalg.vector_norm(vec, dim=-1, keepdim=True), quat[..., :1])
    return vec / (.5 * torch.sinc(angle / (2 * torch.pi)))


@torch.no_grad()
def planted_seed(body, q, t, sole_indices, back_m, ground_target, *, back_xy=None,
                 projection=None, sole_window=.002, return_receipt=False):
    """Ground a rigid back step, with optional bounded, re-skinned bilateral roll."""
    mat = torch.as_tensor(body.model_to_chair, dtype=t.dtype, device=t.device)
    backwards = t.new_tensor((0., -1.) if back_xy is None else (0., 0.))
    if back_xy is not None:
        backwards = torch.as_tensor(back_xy, dtype=t.dtype, device=t.device)
    direction = F.normalize(backwards, dim=0)
    indices = sole_indices if isinstance(sole_indices, tuple) and len(sole_indices) == 2 else (sole_indices,)
    indices = tuple(torch.as_tensor(i, dtype=torch.long, device=t.device).flatten() for i in indices)
    before = body(q, t)[0]
    raw = [before[i, 2].min().item() for i in indices]
    initial_q = q.clone()
    moved = t + torch.cat((back_m * direction, t.new_zeros(1))) @ mat
    rolls = []
    if projection and len(indices) == 2:
        remaining = math.radians(projection["max_roll_deg"])
        for _ in range(projection["iterations"]):
            v = body(initial_q, moved)[0]
            left, right = (v[i][v[i, 2].argmin()] for i in indices)
            separation = right - left
            gap = separation[2].item()
            span = torch.linalg.vector_norm(separation[:2]).item()
            if abs(gap) <= projection["tolerance_m"] or span <= 1e-7 or remaining <= 1e-7:
                break
            turn = min(remaining, max(-remaining, math.atan2(gap, span)))
            axis = torch.stack((-separation[1], separation[0], separation.new_zeros(()))) / span
            initial_q[0] = _axis_angle(_multiply(_quat((axis * turn) @ mat), _quat(initial_q[0])))
            rolls.append(math.degrees(turn))
            remaining -= abs(turn)
    v = body(initial_q, moved)[0]
    minima = [v[i, 2].min().item() for i in indices]
    lower, upper = -min(minima), sole_window - max(minima)
    lift = lower + ground_target
    if lower <= upper:
        lift = min(upper, max(lower, lift))
    moved = moved + t.new_tensor((0., 0., lift)) @ mat
    actual = body(initial_q, moved)[0]
    final = [actual[i, 2].min().item() for i in indices]
    receipt = dict(raw_sole_min_z_m=raw, pre_vertical_sole_min_z_m=minima,
                   grounded_sole_min_z_m=final, roll_sequence_deg=rolls,
                   common_shift_interval_m=[lower, upper], common_shift_feasible=lower <= upper,
                   vertical_shift_m=lift, rigid_back_m=float(back_m),
                   root_ground_delta_xyz_m=((moved - t) @ mat.T).tolist(),
                   bilateral_planted=len(final) == 2 and all(-1e-6 <= x <= sole_window + 1e-6 for x in final))
    return (initial_q, moved, receipt) if return_receipt else (initial_q, moved)


def _load_input(path):
    with np.load(path, allow_pickle=False) as archive:
        mandatory = {*SHAPES, *ATLAS, "loo_reliability"}
        fields = set(archive.files)
        if not mandatory <= fields or fields - mandatory not in (set(), set(WARM)):
            raise ValueError("P9A input violates the closed runtime field contract.")
        conf = archive["confidence"]
        reliab = archive["loo_reliability"]
        if reliab.shape not in ((55,), (3, 55)):
            raise ValueError("LOO reliability must use [55] or [3,55].")
        shapes = dict(SHAPES, loo_reliability=reliab.shape)
        if fields - mandatory:
            shapes.update(WARM)
        values = {}
        for name, shape in shapes.items():
            value = archive[name]
            if value.shape != shape or value.dtype.kind not in "fiu":
                raise ValueError(f"Expected {name} with numeric shape {shape}.")
            if name == "uv":
                value = np.where(conf[..., None] > 0, value, 0)
            values[name] = value.astype(np.float32)
            if not np.isfinite(values[name]).all():
                raise ValueError(f"Expected finite {name}.")
        for name in ("confidence", "loo_reliability"):
            if np.any((values[name] < 0) | (values[name] > 1)):
                raise ValueError(f"{name} must be in [0,1].")
        used = []
        for name in ATLAS:
            ids = archive[name]
            if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or
                    ids.min() < 0 or ids.max() >= 10475 or len(np.unique(ids)) != len(ids)):
                raise ValueError(f"Invalid vertex indices for {name}.")
            used.extend(ids.tolist())
            values[name] = ids.astype(np.int64)
        if len(set(used)) != len(used):
            raise ValueError("Runtime contact atlases overlap.")
    return values


def _load_sdf(path, expected_step, device):
    with np.load(path, allow_pickle=False) as archive:
        volume = archive["sdf_zyx"]
        dims = archive["dims_xyz"]
        origin = archive["origin_xyz_m"]
        step = archive["step_xyz_m"]
        if (volume.ndim != 3 or volume.dtype != np.float32 or min(volume.shape) < 2 or
                not np.array_equal(dims, volume.shape[::-1]) or not np.isfinite(volume).all() or
                origin.shape != (3,) or not np.isfinite(origin).all() or
                step.shape != (3,) or not np.allclose(step, expected_step, atol=1e-10, rtol=0) or
                not archive["inside_negative"].item() or archive["units"].item() != "m"):
            raise ValueError("Expected metric inside-negative SDF at the locked resolution.")
        cad_sha = str(archive["cad_sha256"].item())
    field = torch.from_numpy(volume).to(device)[None, None]
    return (field, field.new_tensor(origin), field.new_tensor(origin + step * (dims - 1))), cad_sha


def _mean(value, weight):
    return (value * weight).sum() / weight.sum().clamp_min(1e-8)


def _limb_bend(j, a, b, c):
    x, y = F.normalize(j[b] - j[a], dim=0), F.normalize(j[c] - j[b], dim=0)
    return torch.atan2(torch.linalg.vector_norm(torch.cross(x, y, dim=0)), x @ y)


class _Energy:
    def __init__(self, inputs, model, sdf, config, variant, backward):
        self.inp, self.sdf, self.backward = inputs, sdf, backward
        self.geo, self.obs, self.prior = (config[name] for name in ("geometry", "observations", "prior"))
        self.parts = [inputs[name] for name in ATLAS]
        label = model.weights.argmax(1)
        is_hand = (label >= 25) | (label == 20) | (label == 21)
        self.margin = torch.where(is_hand, self.geo["hand_margin_m"], self.geo["body_margin_m"])
        self.contact_mask = torch.zeros_like(is_hand)
        self.contact_mask[torch.cat(self.parts)] = True
        count = self.geo["support_directions"]
        theta = torch.arange(count, device=label.device, dtype=model.template.dtype) * (2 * math.pi / count)
        self.axes = torch.stack((theta.cos(), theta.sin()), -1)
        conf = inputs["confidence"]
        support = (conf > 0).float().mean(0)
        floor = self.obs["view_support_floor"]
        if variant == "full_2d_equal":
            self.weight = (conf > 0).float()
        else:
            self.weight = conf * inputs["loo_reliability"] * (floor + (1-floor) * support)
            if variant == "weak_wrist_2d":
                self.weight[:, [20, 21]] *= self.obs["weak_wrist_factor"]
        self.proximal, self.distal = torch.tensor(BONES, device=label.device).unbind(1)
        self.obs_vec = inputs["uv"][:, self.distal] - inputs["uv"][:, self.proximal]
        self.bone_weight = torch.minimum(self.weight[:, self.proximal], self.weight[:, self.distal])
        self.bone_weight *= torch.linalg.vector_norm(self.obs_vec, dim=-1) > 1e-6
        self.fractions = model.template.new_tensor(self.prior["self_samples"])[None, :, None]
        self.radius = model.template.new_tensor(self.prior["self_radius_m"])

    def _vision(self, joints):
        xyz = joints[None] @ self.inp["R"].transpose(1, 2) + self.inp["camera_t"][:, None]
        h = xyz @ self.inp["K"].transpose(1, 2)
        depth_limit = self.obs["camera_depth_floor_m"]
        uv = h[..., :2] / h[..., 2:].clamp_min(depth_limit)
        scale = self.obs["pixel_scale"]
        delta = self.obs["robust_delta_px"] / scale
        pix = ((uv - self.inp["uv"]) / scale).square().sum(-1)
        reprojection = delta**2 * (torch.sqrt(1 + pix / delta**2) - 1)
        reprojection += F.relu(depth_limit - xyz[..., 2]).square()
        estimated = uv[:, self.distal] - uv[:, self.proximal]
        diff = F.normalize(estimated, dim=-1) - F.normalize(self.obs_vec, dim=-1)
        eps = self.obs["bone_charbonnier"]
        bone = (diff.square().sum(-1) + eps**2).sqrt() - eps
        return _mean(reprojection, self.weight), _mean(bone, self.bone_weight)

    def _limits(self, q, j):
        p = self.prior
        bends = torch.stack([_limb_bend(j, a, b, c)
                             for a, b, c in ((16, 18, 20), (17, 19, 21), (1, 4, 7), (2, 5, 8))])
        hinge = torch.deg2rad(q.new_tensor([p["elbow_bend_deg"]]*2 + [p["knee_bend_deg"]]*2))
        bound = torch.deg2rad(q.new_tensor([p["hip_deg"]]*2 + [p["spine_deg"]]*3 + [p["wrist_deg"]]*2))
        local = torch.linalg.vector_norm(q[[1, 2, *TORSO, 20, 21]], dim=-1)
        return F.relu(bends - hinge).square().mean() + F.relu(local - bound).square().mean()

    def _self_proxy(self, j):
        # Use interior samples and omit shared hinge endpoints from the folded-arm proxy.
        s = j[[16, 17, 18, 19, 0, 1, 2]][:, None]
        e = j[[18, 19, 20, 21, 12, 4, 5]][:, None]
        points = torch.lerp(s, e, self.fractions)
        a, b = (0, 1, 0, 1, 2, 3), (2, 3, 4, 4, 4, 4)
        dx = points[list(a), :, None] - points[list(b), None, :]
        # For adjacent bones, compare corresponding proximal-to-distal samples.
        same_arm = torch.linalg.vector_norm(points[[0, 1]] - points[[2, 3]], dim=-1).amin(1)
        torso = torch.linalg.vector_norm(dx[2:], dim=-1).amin((1, 2))
        r = self.radius
        target = torch.stack((r[1]+r[2], r[1]+r[2], r[0]+r[2], r[0]+r[2]))
        violations = torch.cat((
            r[0]+r[1]-same_arm, target-torso,
            r[3]+r[4]-torch.linalg.vector_norm(points[[5, 6], -1]-j[0], dim=-1),
            (2*r[5]-torch.linalg.vector_norm(j[4]-j[5])).reshape(1),
            (2*r[6]-torch.linalg.vector_norm(j[20]-j[21])).reshape(1),
            2*r[7]-torch.linalg.vector_norm(points[5]-points[6], dim=-1),
        ))
        return F.relu(violations).square().mean()

    def __call__(self, q, v, joints, dq):
        g = self.geo
        scale2 = g["distance_scale_m"]**2
        field, origin, last = self.sdf
        sdf = sample_sdf(field, v, origin, last)
        outside = torch.linalg.vector_norm(F.relu(origin-v) + F.relu(v-last), dim=-1)
        z = v[:, 2]
        noncontact, _ = separated_cad_loss(sdf, self.contact_mask, self.margin, g["palm_window_m"])
        # Contact soles still have to clear the CAD, but their target only uses ground z.
        violations = F.relu(torch.where(self.contact_mask, 0., self.margin) - sdf)
        cad = (noncontact + violations.square().mean() +
               g["collision_peak_multiplier"] * violations.square().max()) / scale2
        palms, soles = self.parts[:2], self.parts[2:]
        contact = sum(table_contact_loss(
            v[ids], sdf[ids], self.inp["tabletop_lo_xy"], self.inp["tabletop_hi_xy"],
            self.inp["tabletop_z"], g["palm_window_m"], g["table_inset_m"],
            g["table_height_window_m"]).mean() for ids in palms) / (2 * scale2)
        sole_z = [z[ids] for ids in soles]
        sole = sum(_window(k, 0, g["sole_window_m"]).mean() for k in sole_z) / (2 * scale2)
        ground = F.relu(g["ground_margin_m"] - z.min()).square() / scale2
        reprojection, bone = self._vision(joints)
        supports = torch.cat([v[ids, :2] for ids in self.parts]) @ self.axes.T
        margin = supports.amax(0) - v[:, :2].mean(0) @ self.axes.T
        balance = F.relu(g["support_inset_m"] - margin).square().mean() / scale2
        pose = (dq.square().mean() + self.prior["axis_twist_weight"] *
                q[list(TORSO), 1].square().mean()) / math.radians(self.prior["neutral_pose_scale_deg"])**2
        out_penalty = (outside.square().mean() + outside.square().max()) / scale2
        loss = torch.stack((cad, contact, ground, sole, reprojection, bone, self._limits(q, joints),
                            self._self_proxy(joints)/scale2, balance, pose, out_penalty))
        with torch.no_grad():
            torso = (joints[16] + joints[17] - joints[1] - joints[2]) * .5
            lean = torch.rad2deg(torch.atan2(-torso[:2] @ self.backward, torso[2]))
            left, right = (sdf[ids] for ids in palms)
            fraction = lambda x, high: ((x >= 0) & (x <= high)).to(x.dtype).mean()
            metrics = torch.stack((
                lean, joints[0, 2], sole_z[0].min(), sole_z[1].min(), z.min(), sdf.min(),
                F.relu(-sdf.min()), (outside > 0).sum().to(v.dtype),
                left.mean(), right.mean(), left.min(), right.min(),
                fraction(left, g["palm_window_m"]), fraction(right, g["palm_window_m"]),
                fraction(sole_z[0], g["sole_window_m"]), fraction(sole_z[1], g["sole_window_m"]),
            ))
        return loss, metrics


def _run_seed(model, energy, q0, t0, center, config, path, betas):
    opt = config["optimization"]
    mat = model.model_to_chair
    box = t0.new_tensor(opt["root_box_m"])
    start_delta = (t0-center) @ mat.T
    if bool((start_delta.abs() >= box).any()):
        raise ValueError("A seed starts outside its shared root box.")
    root = torch.nn.Parameter(torch.atanh(start_delta / box))
    rotation = torch.nn.Parameter(q0.new_zeros((len(FIT), 3)))
    base = _quat(q0[list(FIT)])
    adam = torch.optim.Adam((root, rotation), lr=opt["lr_stage1"], betas=opt["adam_betas"],
                            eps=opt["adam_eps"], foreach=False, fused=False)
    objective = [q0.new_tensor([config["weights"][stage][term] for term in LOSS])
                 for stage in ("stage1", "stage2")]
    rotation_cap = math.radians(opt["pose_update_cap_deg"])
    rows = []
    phase = {}
    torch.cuda.synchronize()
    tick = perf_counter()
    for step in range(opt["steps"] + 1):
        late = step >= opt["stage_switch_step"]
        done = step == opt["steps"]
        if step == opt["stage_switch_step"]:
            torch.cuda.synchronize()
            phase["stage1_seconds"] = perf_counter() - tick
            tick = perf_counter()
            adam.param_groups[0]["lr"] = opt["lr_stage2"]
        with torch.set_grad_enabled(not done):
            norm = torch.sqrt(rotation.square().sum(-1, keepdim=True) + 1e-12)
            dq = rotation * (rotation_cap * torch.tanh(norm / rotation_cap) / norm)
            q = q0.clone()
            q[list(FIT)] = _axis_angle(_multiply(base, _quat(dq)))
            t = center + (box * torch.tanh(root)) @ mat
            vertices, joints = model(q, t)
            loss, metrics = energy(q, vertices, joints, dq)
            cost = loss @ objective[int(late)]
            common = loss.detach() @ objective[1]
        if step % config["trace"]["stride"] == 0 or done:
            rows.append(torch.cat((
                q.new_tensor([step, 1 + late]), cost.detach()[None], common[None],
                loss.detach(), metrics, t.detach() @ mat.T,
            )))
        if not done:
            adam.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_((root, rotation), opt["gradient_clip"], error_if_nonfinite=True)
            adam.step()
    torch.cuda.synchronize()
    phase["stage2_seconds"] = perf_counter() - tick
    curve = torch.stack(rows).cpu().numpy()
    if not np.isfinite(curve).all():
        raise RuntimeError("Nonfinite fitness or trajectory.")
    save_shape_pose(path, q.cpu().numpy(), t.cpu().numpy(), betas)
    final_metrics = dict(zip(METRICS, metrics.tolist()))
    final_metrics["terminal_eligible"] = final_metrics["out_of_grid_vertices"] == 0
    final_metrics["ever_out_of_grid"] = bool((curve[:, COLUMNS.index("out_of_grid_vertices")] > 0).any())
    hit_box = box - ((t - center) @ mat.T).abs() < config["selection"]["interior_tolerance_m"]
    final_metrics["raw_box_limit_reached"] = bool(hit_box.any())
    losses = dict(zip(LOSS, loss.tolist()))
    return curve, dict(status="completed", file=path.name, sha256=_sha(path), energy=common.item(),
                       self_proxy=losses["self"], loss_terms=losses, metrics=final_metrics,
                       steps=opt["steps"], timing=phase)


@torch.no_grad()
def _starts(model, inputs, config, warm, warm_only):
    opt, geo = config["optimization"], config["geometry"]
    raw_q = inputs["q"].clone()
    raw_q[22, 0].clamp_(min=math.radians(opt["jaw_min_open_deg"]))
    raw_q[25:] *= opt["neutral_hand_scale"]
    _, j = model(raw_q, inputs["t"], mesh=False)
    pelvis_xy = j[0, :2]
    nearest = pelvis_xy.clamp(inputs["tabletop_lo_xy"], inputs["tabletop_hi_xy"])
    outside = pelvis_xy - nearest
    away = torch.where(torch.linalg.vector_norm(outside) > 1e-6, outside,
                       pelvis_xy.new_tensor(opt["world_back_fallback_xy"]))
    away = F.normalize(away, dim=0)
    soles = (inputs["left_sole"], inputs["right_sole"])
    q0, t0, alignment = planted_seed(
        model, raw_q, inputs["t"], soles, 0., opt["ground_seed_target_m"],
        back_xy=away, projection=config["ground_projection"], sole_window=geo["sole_window_m"],
        return_receipt=True,
    )
    starts = []
    if not warm_only:
        if not alignment["bilateral_planted"]:
            raise ValueError(f"No valid bilateral starting support: {json.dumps(alignment)}")
        for k, back in enumerate(opt["seed_back_m"]):
            # Horizontal translation leaves all world z values unchanged.
            delta = torch.cat((back * away, t0.new_zeros(1))) @ model.model_to_chair
            starts.append((f"seed_{k}", q0, t0 + delta, t0,
                           dict(alignment, rigid_back_m=back)))
    if warm or warm_only:
        if "warm_q" not in inputs:
            raise ValueError("Warm start requested without warm_q/warm_t.")
        q, t = inputs["warm_q"].clone(), inputs["warm_t"]
        q[22, 0].clamp_(min=math.radians(opt["jaw_min_open_deg"]))
        q[25:] *= opt["neutral_hand_scale"]
        v = model(q, t)[0]
        z = [v[ids, 2].min().item() for ids in soles]
        starts.append(("seed_warm_p8a_fixed", q, t, t,
                       dict(source="warm", own_root_box_center=True, grounded_sole_min_z_m=z,
                            bilateral_planted=all(0 <= value <= geo["sole_window_m"] for value in z))))
    return starts, away, alignment


def run(args):
    # Deterministic cuBLAS and no TF32 reduction. The fixed-volume adjoint avoids
    # CUDA grid_sample's nondeterministic accumulation into volume gradients.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("P9A optimization requires the CUDA environment.")
    started = perf_counter()
    config = json.loads(args.protocol.read_text(encoding="utf-8-sig"))["gpu"]
    opt, geo = config["optimization"], config["geometry"]
    if (not 0 < opt["stage_switch_step"] < opt["steps"] or len(opt["seed_back_m"]) != 4
            or config["trace"]["stride"] < 1):
        raise ValueError("Expected two nonempty optimization phases, four seeds and positive trace stride.")
    values = _load_input(args.input)
    if np.any(values["tabletop_hi_xy"] - values["tabletop_lo_xy"] <= 2 * geo["table_inset_m"]):
        raise ValueError("The inset removes the finite tabletop.")
    device = torch.device("cuda")
    body = ShapeBodyModel(args.model, values["betas"]).to(device)
    if len(body.template) != 10475:
        raise ValueError("Unexpected SMPL-X topology.")
    inp = {key: torch.as_tensor(v, device=device) for key, v in values.items()}
    sdf, cad_sha = _load_sdf(args.sdf, geo["expected_voxel_m"], device)
    starts, away, alignment = _starts(body, inp, config, args.warm, args.warm_only)
    objective = _Energy(inp, body, sdf, config, args.variant, away)
    args.output.mkdir(parents=True, exist_ok=False)
    seed_rows, traces = {}, {}
    wall = dict(load_and_prepare_seconds=perf_counter()-started, pure_k4_seconds=0., warm_seconds=0.)
    for seed_id, q, t, center, ground in starts:
        tick = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            trace, entry = _run_seed(body, objective, q, t, center, config,
                                     args.output / f"{seed_id}.npz", values["betas"])
            traces[seed_id] = trace
        except RuntimeError as error:
            entry = dict(status="error", error=str(error))
        elapsed = perf_counter() - tick
        entry.setdefault("timing", {})["total_seconds"] = elapsed
        entry["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        entry["seed_grounding"] = ground
        entry["root_box_center_native_m"] = center.tolist()
        seed_rows[seed_id] = entry
        bucket = "warm_seconds" if seed_id.startswith("seed_warm") else "pure_k4_seconds"
        wall[bucket] += elapsed
        print(f"{seed_id}: {entry['status']}, {elapsed:.2f} s", flush=True)
    ranked = sorted((row["energy"], -row["metrics"]["min_sdf_m"], seed_id)
                    for seed_id, row in seed_rows.items()
                    if not seed_id.startswith("seed_warm") and row["status"] == "completed"
                    and row["metrics"]["terminal_eligible"])
    selected = ranked[0][2] if ranked else None
    trace_path = args.output / "trace.npz"
    np.savez(trace_path, columns=np.asarray(COLUMNS), **traces)
    payload = dict(
        selected_id=selected, selected_sha256=seed_rows[selected]["sha256"] if selected else None,
        ranked_ids=[row[2] for row in ranked], seeds=seed_rows, variant=args.variant,
        trace=dict(file=trace_path.name, sha256=_sha(trace_path), columns=COLUMNS),
        input_sha256=_sha(args.input), model_sha256=_sha(args.model),
        protocol_sha256=_sha(args.protocol), sdf_sha256=_sha(args.sdf), cad_sha256=cad_sha,
        initial_back_direction_xy=away.tolist(), raw_ground_alignment=alignment,
        sdf_range_m=[sdf[1].tolist(), sdf[2].tolist()],
        device=torch.cuda.get_device_name(), torch=torch.__version__,
        torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        gradients="grid_sample forward and deterministic fixed-grid point-only trilinear derivative",
        timing=wall,
    )
    wall["total_wall_seconds"] = perf_counter() - started
    (args.output / "sealed.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    return payload


def main():
    install_intent_read_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("input", "sdf", "model", "protocol", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    warm = parser.add_mutually_exclusive_group()
    warm.add_argument("--warm", action="store_true")
    warm.add_argument("--warm-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
