"""Freeze the prior pose and give each leg and the pelvis its own residual."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("foot_amplitude_study")))
import amplitude_model as amplitude
from direct_model import digest, read

RESULTS = HERE / "results"
PARENT = amplitude.RESULTS / "selection.json"
MODES = ("full_gradient", "lifted_leg_only")
LEGS = ((1, 4, 7, 10), (2, 5, 8, 11))


class SplitLower(nn.Module):
    def __init__(self, previous, indices):
        super().__init__()
        self.previous = previous.requires_grad_(False).eval()
        joints = indices // 3
        left, right = [torch.isin(joints, torch.tensor(leg)) for leg in LEGS]
        self.adapters = nn.ModuleList()
        for name, mask in zip(("left", "right", "root"), (left, right, ~(left | right)), strict=True):
            slots = mask.nonzero().flatten()
            self.register_buffer(f"{name}_slots", slots, persistent=False)
            self.adapters.append(nn.Linear(135, len(slots)))
        for adapter in self.adapters:
            nn.init.zeros_(adapter.weight)
            nn.init.zeros_(adapter.bias)

    def forward(self, features):
        raw = self.previous(features)
        adapted = F.layer_norm(features, (features.shape[-1],))
        for slots, adapter in zip((self.left_slots, self.right_slots, self.root_slots), self.adapters, strict=True):
            raw = raw.index_add(1, slots, adapter(adapted))
        return raw


def lifted_leg_only(q, t, side):
    ids = torch.arange(q.shape[1], device=q.device)
    left = torch.isin(ids, ids.new_tensor(LEGS[0]))
    right = torch.isin(ids, ids.new_tensor(LEGS[1]))
    enabled = ((side[:, None] == 1) & left) | ((side[:, None] == -1) & right)
    return torch.where(enabled[..., None], q, q.detach()), t.detach()


def height_loss(data, q, t, indices, floor, routed):
    regions, values, sides = floor
    direction = sides[indices]
    lifted = direction != 0
    if routed:
        q, t = lifted_leg_only(q, t, direction)
    predicted = amplitude.predicted_gaps(data, q, t, indices, regions)
    columns = (direction == -1).long()[:, None]
    errors = F.smooth_l1_loss(predicted.gather(1, columns)[:, 0] / .012,
                             values[indices].gather(1, columns)[:, 0] / .012,
                             beta=.32, reduction="none")
    return .34 * (errors * lifted).sum() / lifted.sum().clamp_min(1)


def sources():
    old_floor = read(PARENT)["modes"]["old_floor"]
    return {record["seed"]: record for record in old_floor["trials"]}, old_floor["representative"], amplitude.beginnings()


def starting_model(source, seed, starting):
    return amplitude.checkpoint(source, starting[0][seed], starting[2]).requires_grad_(False)


def checkpoint(source, record, starting):
    assert record["initial_sha256"] == starting[0][record["seed"]]["sha256"]
    path = HERE / record["path"]
    assert digest(path) == record["sha256"]
    model = starting_model(source, record["seed"], starting)
    model.lower = SplitLower(model.lower, model.indices)
    model.lower.adapters.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval().requires_grad_(False)
