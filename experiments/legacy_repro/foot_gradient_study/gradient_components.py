"""Split lower-body head and lifted-leg route for the historical foot-gradient study.

R3-D migrated pure symbols only; model loading, file paths, dynamic path
insertion and training data access are not migrated. Provenance is recorded in
the package README and migration registry.
"""

import torch
from torch import nn
from torch.nn import functional as F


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
