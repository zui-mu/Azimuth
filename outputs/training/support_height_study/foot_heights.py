"""Registered SMPL-X sole targets for the continuous-height pilot."""
import torch
from torch import nn

from azimuth.collision import _body_regions
from azimuth.training.mesh_training import _BodySubset


PAD_ORDER = (
    ("left", "heel"),
    ("left", "forefoot"),
    ("right", "heel"),
    ("right", "forefoot"),
)


class FootPads(nn.Module):
    """Return four scene-frame anchors from batched native SMPL-X parameters."""

    def __init__(self, body):
        super().__init__()
        regions = _body_regions(body.template)
        pads = [torch.as_tensor(regions[side][part], device=body.template.device, dtype=torch.long)
                for side, part in PAD_ORDER]
        if not all(len(indices) for indices in pads):
            raise ValueError("Expected nonempty SMPL-X heel and forefoot regions on both feet.")
        selected = torch.cat(pads).unique(sorted=True)
        self.skin = _BodySubset(body, selected)
        for column, indices in enumerate(pads):
            self.register_buffer(f"region_{column}", torch.searchsorted(selected, indices))

    def forward(self, q, t):
        vertices, _ = torch.vmap(self.skin)(q, t)
        anchors = []
        for column in range(len(PAD_ORDER)):
            region = vertices.index_select(1, getattr(self, f"region_{column}"))
            sorted_z = region[..., 2].topk(min(6, region.shape[1]), dim=1, largest=False).indices
            lowest = region.gather(1, sorted_z[..., None].expand(-1, -1, 3))
            anchors.append(lowest.mean(dim=1))
        return torch.stack(anchors, dim=1)


def floor_heights(data):
    """Return registered floor Z for each case in dataset row order."""
    floors = [data.assets[item["row"]["furniture"]]["floor_z"] for item in data.items]
    return data.q.new_tensor(floors)


def height_conditions(data, reference_pads, base_pads=None):
    """Return desired height above the floor, or desired-minus-base height, in metres."""
    target_z = reference_pads[..., 2]
    if base_pads is not None:
        return target_z - base_pads[..., 2]
    return target_z - floor_heights(data).to(target_z)[:, None]
