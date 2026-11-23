"""Matched offline feasibility search for support state and foot landing cues."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("crossbar_diagnostic_study")))
sys.path.insert(0, str(HERE.with_name("joint_contact_study")))

from azimuth.training.pose_net import unpack_pose
from freedom import LOWER, accepted, assess_single, candidate_rank, project_joints, replace
from joint_loss import ContactViolations, _seat_slack


MODES = ("state", "height", "xyz")
SIDES = ("left", "right")
STAGES = (3., 24.)
DEFAULT_BUDGET = (42, 52)
CONTACT_UNIT_M = .004
TARGET_UNIT_M = .020
SAFE_MARGIN_M = .0004
TARGET_WEIGHT = 3.


def support_mask(support):
    """Normalize named feet or a left/right boolean mask on the CPU."""
    if isinstance(support, torch.Tensor):
        support = support.tolist()
    items = list(support)
    if len(items) == 2 and all(isinstance(item, bool) for item in items):
        return torch.tensor(items, dtype=torch.bool)
    if items and all(isinstance(item, str) and item in SIDES for item in items):
        return torch.tensor([side in items for side in SIDES], dtype=torch.bool)
    raise ValueError("Expected named supporting feet or an ordered left/right mask.")


def pad_landmarks(vertices, pads):
    """Use the same mean of the six lowest patch vertices as the image cues."""
    stations = []
    for indices in pads:
        region = vertices[indices]
        lowest = region[:, 2].topk(min(6, len(region)), largest=False).indices
        stations.append(region[lowest].mean(dim=0))
    return torch.stack(stations)


def target_loss(current, targets, usable, mode):
    """Add vertical supervision, then horizontal supervision under constant weight."""
    if mode == "state" or not usable.any():
        return current.sum() * 0.
    delta = (current[usable] - targets[usable]) / TARGET_UNIT_M
    axes = delta[:, 2:] if mode == "height" else delta
    penalties = F.smooth_l1_loss(axes, torch.zeros_like(axes), reduction="none", beta=.5)
    return penalties.sum(dim=1).mean()


class SearchCase:
    """Precompute the fixed camera, skin subset, and registered scene tensors."""

    def __init__(self, runtime, norm, data, index, raw_start, active, planted, mode, targets, usable):
        self.norm = norm
        self.raw_start = raw_start
        self.active = active
        self.base = raw_start * norm["scale"] + norm["mean"]
        self.scales = torch.where(active >= 66, .045, .30)
        self.mode = mode
        self.targets = targets
        self.usable = usable
        self.planted = planted
        self.lifted = {"left": 0, "right": 1}.get(data.items[index]["row"]["action"])

        geometry = ContactViolations(runtime.body, data)
        group = int(data.groups[index])
        self.surface = geometry.surface
        self.faces = geometry.bar_faces
        self.seat = geometry.seat_indices
        self.seat_geometry = (
            geometry.seat_low[group:group+1],
            geometry.seat_high[group:group+1],
            geometry.seat_z[group:group+1],
        )
        self.soles = (geometry.left_sole, geometry.right_sole)
        self.pads = (geometry.left_heel, geometry.left_forefoot, geometry.right_heel, geometry.right_forefoot)
        asset = data.assets[data.items[index]["row"]["furniture"]]
        self.low = raw_start.new_tensor([box["min"] for box in asset["collision_boxes"]])
        self.high = raw_start.new_tensor([box["max"] for box in asset["collision_boxes"]])
        self.floor = geometry.floors[group]

        self.cameras = data.tokens[index:index + 1, :, 1170:1186]
        self.projected_target, depth = project_joints(data.joints[index:index+1, :22], self.cameras)
        self.in_frame = ((depth > .05) & ((self.projected_target >= 0.) & (self.projected_target <= 1.)).all(dim=-1))
        if not self.in_frame.any():
            raise ValueError("The diagnostic requires at least one reference joint in frame.")
        self.resolution = raw_start.new_tensor((512., 384.))

    def normalized_pose(self, delta):
        absolute = self.base.index_add(0, self.active, delta * self.scales)
        raw = (absolute - self.norm["mean"]) / self.norm["scale"]
        return replace(self.raw_start, raw, self.active)

    def skin(self, raw):
        pose, transl = unpack_pose(raw * self.norm["scale"] + self.norm["mean"], self.norm["fixed"])
        return self.surface(pose, transl)

    def calculate_geometry(self, vertices):
        triangles = vertices[self.faces]
        edge_centers = (triangles + triangles.roll(-1, dims=1)) / 2
        points = torch.cat((vertices, edge_centers.flatten(0, 1), triangles.mean(dim=1)))[:, None]
        depth = torch.minimum(points - self.low, self.high - points).amin(dim=-1).amax(dim=0)
        collision = ((depth + SAFE_MARGIN_M).relu() / CONTACT_UNIT_M).square().sum()

        ground = ((self.floor + SAFE_MARGIN_M - vertices[:, 2].min()).relu() / CONTACT_UNIT_M).square()
        feet = torch.stack([vertices[ids, 2].amin() - self.floor for ids in self.soles])
        planted = feet[self.planted]
        support_errors = (SAFE_MARGIN_M - planted).relu() + (planted - .004).relu()
        support_penalty = (support_errors / CONTACT_UNIT_M).square().sum()
        seat = _seat_slack(vertices[self.seat][None], *self.seat_geometry).squeeze()
        seat_penalty = (seat / CONTACT_UNIT_M).square()
        lifted_penalty = feet.new_zeros(())
        if self.lifted is not None:
            clearance = feet[self.lifted] - feet[1 - self.lifted]
            lifted_penalty = ((.009 - clearance).relu() / CONTACT_UNIT_M).square()
        return collision + ground + 1.5 * (support_penalty + seat_penalty + lifted_penalty)

    def loss(self, delta, geometry_weight):
        vertices, joints = self.skin(self.normalized_pose(delta))
        pixels, depth = project_joints(joints[None, :22], self.cameras)
        error = ((pixels - self.projected_target) * self.resolution)[self.in_frame]
        visual = F.smooth_l1_loss(error / 5., torch.zeros_like(error), beta=.6)
        visual = visual + (.05 - depth[self.in_frame]).relu().mean() * 10.
        anchors = pad_landmarks(vertices, self.pads)
        cues = target_loss(anchors, self.targets, self.usable, self.mode)
        return visual + geometry_weight * self.calculate_geometry(vertices) + TARGET_WEIGHT * cues + .01 * delta.square().mean()

    @torch.no_grad()
    def assess(self, runtime, data, index, raw):
        row = assess_single(runtime, self.norm, data, index, raw)
        vertices, _ = self.skin(raw)
        positions = pad_landmarks(vertices, self.pads)
        row["pad_landmarks_m"] = positions.tolist()
        if self.usable.any():
            errors = (positions[self.usable] - self.targets[self.usable]) * 1000.
            row["target_mean_error_mm"] = errors.norm(dim=1).mean().item()
            row["target_z_mae_mm"] = errors[:, 2].abs().mean().item()
        return row


def solve(runtime, norm, data, index, raw_start, support, mode, targets=None, valid=None, *,
          active=None, budget=DEFAULT_BUDGET):
    """Evaluate a fixed-cap search, choosing among its full-mesh checked snapshots.

    The motion objective, two geometry stages, region samples, and ranking are
    shared. Only which support-pad coordinates are exposed changes across modes.
    Search is diagnostic. The exact evaluator keeps the dataset's known support.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown landing-cue mode {mode!r}.")
    if len(budget) != len(STAGES) or any(steps <= 0 for steps in budget):
        raise ValueError("Expected a positive iteration cap for each geometry stage.")
    raw_start = torch.as_tensor(raw_start, dtype=norm["mean"].dtype, device=norm["mean"].device).detach()
    if raw_start.shape != (69,) or not torch.isfinite(raw_start).all():
        raise ValueError("The start must be a finite normalized 69-parameter pose.")
    dofs = tuple(LOWER if active is None else active)
    if not dofs or min(dofs) < 0 or max(dofs) >= 69 or len(set(dofs)) != len(dofs):
        raise ValueError("The variable parameters must be distinct coordinates in [0, 69).")
    idx = torch.tensor(dofs, dtype=torch.long, device=raw_start.device)
    planted = support_mask(support).to(raw_start.device)
    if not planted.any():
        raise ValueError("The diagnostic requires a supporting foot.")
    usable = torch.zeros(4, dtype=torch.bool, device=raw_start.device)
    if mode != "state":
        if targets is None:
            raise ValueError(f"Mode {mode!r} requires the four pad targets.")
        targets = torch.as_tensor(targets, dtype=raw_start.dtype, device=raw_start.device).detach()
        if targets.shape != (4, 3):
            raise ValueError("Targets must contain the left heel/forefoot and right heel/forefoot in metres.")
        mask = torch.ones_like(usable) if valid is None else torch.as_tensor(valid, dtype=torch.bool,
                                                                              device=raw_start.device)
        if mask.shape != (4,):
            raise ValueError("Target validity must contain one entry per pad.")
        usable = planted.repeat_interleave(2) & mask & torch.isfinite(targets).all(dim=1)

    case = SearchCase(runtime, norm, data, index, raw_start, idx, planted, mode, targets, usable)
    delta = raw_start.new_zeros(len(idx), requires_grad=True)
    initial = case.assess(runtime, data, index, raw_start)
    trials = []
    for geometry_weight, steps in zip(STAGES, budget, strict=True):
        optimizer = torch.optim.LBFGS([delta], max_iter=steps, max_eval=(5 * steps + 3) // 4,
                                      line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            objective = case.loss(delta, geometry_weight)
            objective.backward()
            return objective

        optimizer.step(closure)
        state = optimizer.state[delta]
        record = dict(geometry_weight=geometry_weight, budget=steps,
                      iterations=state["n_iter"], evaluations=state["func_evals"])
        with torch.no_grad():
            raw = case.normalized_pose(delta)
            if torch.isfinite(raw).all():
                record["row"] = case.assess(runtime, data, index, raw)
            else:
                record["nonfinite"] = True
                delta.zero_()
        trials.append(record)

    checked = [("initial", initial)] + [(i + 1, t["row"]) for i, t in enumerate(trials) if "row" in t]
    checkpoint, best = min(checked, key=lambda choice: candidate_rank(choice[1]))
    return dict(mode=mode, active=list(dofs), support_mask=planted.tolist(), target_valid=usable.tolist(),
                initial=initial, trials=trials, best_checkpoint=checkpoint, best=best, passed=accepted(best))
