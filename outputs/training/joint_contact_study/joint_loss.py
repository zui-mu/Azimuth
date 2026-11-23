"""Four signed-axis contact violations for the joint-contact pilot.

The learned network is unchanged. Ground, foot, seat, and bar quantities all
come from the same differentiably skinned, final SMPL-X prediction in metres.
"""
import torch
from torch import nn
from torch.nn import functional as F

from azimuth.collision import SIDES, TRIANGLE_TOLERANCE_M, _body_regions
from azimuth.training.mesh_training import _BodySubset


SUPPORT_LIMIT_M = .005
LOSS_SCALE_M = .005
COMPONENTS = ("floor", "planted", "seat", "crossbar")


def _window_slack(gap):
    return (-TRIANGLE_TOLERANCE_M - gap).relu() + (gap - SUPPORT_LIMIT_M).relu()


def _sole_slack(gaps, planted):
    return _window_slack(gaps).masked_fill(~planted, 0.).amax(dim=1)


def _seat_slack(points, low, high, seat_z):
    xy = points[..., :2]
    gap = points[..., 2] - seat_z[:, None]
    outside = (low[:, None, :] - xy).relu() + (xy - high[:, None, :]).relu()
    inside = (outside == 0).all(dim=-1)
    supported = inside.any(dim=1)
    gap_inside = gap.masked_fill(~inside, torch.inf).amin(dim=1)
    gap_inside = torch.where(supported, gap_inside, 0.)
    fallback = torch.linalg.vector_norm(torch.cat((outside, _window_slack(gap)[..., None]), dim=-1), dim=-1)
    return torch.where(supported, _window_slack(gap_inside), fallback.amin(dim=1))


def _bar_slack(samples, low, high, present):
    points = samples[:, :, None, :]
    depth = torch.minimum(points - low[:, None], high[:, None] - points).amin(dim=-1)
    return (depth - TRIANGLE_TOLERANCE_M).relu().masked_fill(~present[:, None], 0.).amax(dim=(1, 2))


def reduce_violations(violations, active, mode):
    """Use common Smooth L1 magnitudes and change only their aggregation."""
    scaled = violations / LOSS_SCALE_M
    penalties = F.smooth_l1_loss(scaled, torch.zeros_like(scaled), reduction="none")
    penalties = penalties.masked_fill(~active, 0.)
    means = penalties.sum(dim=1) / active.sum(dim=1).clamp_min(1)
    if mode == "mean":
        return means.mean()
    if mode == "worst":
        return ((means + penalties.amax(dim=1)) * .5).mean()
    raise ValueError(f"Unknown contact objective {mode!r}")


class ContactViolations(nn.Module):
    """Cache surface and furniture tensors for paired, registered captures."""

    def __init__(self, body, data):
        super().__init__()
        device = body.template.device
        faces = torch.as_tensor(body.faces, device=device)
        rest_y = body.template[:, 1]
        shins = torch.zeros_like(rest_y, dtype=torch.bool)
        for knee, ankle, foot in ((4, 7, 10), (5, 8, 11)):
            shins |= ((rest_y <= body.rest_joints[knee, 1] + .015)
                      & (rest_y >= body.rest_joints[ankle, 1] - .025)
                      & (body.weights[:, [knee, ankle, foot]].sum(dim=1) > .65))
        shin_faces = faces[shins[faces].any(dim=1)]
        if not len(shin_faces):
            raise ValueError("SMPL-X shin surface is empty")
        regions = {f"{side}_{part}": torch.as_tensor(indices, dtype=torch.long, device=device)
                   for side, parts in _body_regions(body.template).items()
                   for part, indices in parts.items()}
        if not all(indices.numel() for indices in regions.values()):
            raise ValueError("SMPL-X template lacks a seat or foot region")
        template_count = len(body.template)
        sample_count = min(768, template_count)
        stride = torch.arange(sample_count, device=device) * template_count // sample_count
        ids = torch.cat((stride, *regions.values(), shin_faces.flatten())).unique(sorted=True)
        self.surface = _BodySubset(body, ids)
        self.register_buffer("sample_indices", ids, persistent=False)
        self.register_buffer("bar_faces", torch.searchsorted(ids, shin_faces), persistent=False)
        for label, indices in regions.items():
            self.register_buffer(label, torch.searchsorted(ids, indices), persistent=False)
        self.register_buffer("seat_indices", torch.cat((self.left_seat, self.right_seat)), persistent=False)
        self.register_buffer("left_sole", torch.cat((self.left_heel, self.left_forefoot)), persistent=False)
        self.register_buffer("right_sole", torch.cat((self.right_heel, self.right_forefoot)), persistent=False)

        assets = list(data.assets.values())
        floors = body.template.new_tensor([asset["floor_z"] for asset in assets])
        seats = [asset.get("seat_contact") for asset in assets]
        have_seat = torch.as_tensor([seat is not None for seat in seats], dtype=torch.bool, device=device)
        seat_low = body.template.new_tensor([[seat[a][0] if seat else 0. for a in ("x", "y")] for seat in seats])
        seat_high = body.template.new_tensor([[seat[a][1] if seat else 0. for a in ("x", "y")] for seat in seats])
        seat_z = body.template.new_tensor([seat["z"] if seat else 0. for seat in seats])
        bars = [[box for box in asset["collision_boxes"] if box["name"] == "geometry_crossbar"] for asset in assets]
        width = max(1, max(map(len, bars)))
        bar_boxes = body.template.new_zeros((len(assets), width, 2, 3))
        bar_valid = torch.zeros((len(assets), width), dtype=torch.bool, device=device)
        for i, parts in enumerate(bars):
            for j, box in enumerate(parts):
                bar_boxes[i, j] = body.template.new_tensor([box["min"], box["max"]])
                bar_valid[i, j] = True
        planted = torch.as_tensor([[side in data.support[item["row"]["id"]] for side in SIDES]
                                   for item in data.items], dtype=torch.bool, device=device)
        for name, value in (("groups", data.groups.to(device)), ("floors", floors),
                            ("seat_low", seat_low), ("seat_high", seat_high), ("seat_z", seat_z),
                            ("have_seat", have_seat), ("bar_boxes", bar_boxes),
                            ("bar_valid", bar_valid), ("planted", planted)):
            self.register_buffer(name, value, persistent=False)

    def active_mask(self, ids):
        groups = self.groups[ids]
        return torch.stack((torch.ones_like(groups, dtype=torch.bool), self.planted[ids].any(dim=1),
                            self.have_seat[groups], self.bar_valid[groups].any(dim=1)), dim=1)

    def forward(self, q, t, ids):
        """Return nonnegative violations ordered floor, planted, seat, crossbar."""
        vertices, _ = torch.vmap(self.surface)(q, t)
        groups = self.groups[ids]
        floor_z = self.floors[groups]
        floor = (floor_z - vertices[..., 2].amin(dim=1) - TRIANGLE_TOLERANCE_M).relu()
        soles = torch.stack((vertices[:, self.left_sole, 2].amin(dim=1),
                             vertices[:, self.right_sole, 2].amin(dim=1)), dim=1)
        planted = _sole_slack(soles - floor_z[:, None], self.planted[ids])
        seat = _seat_slack(vertices[:, self.seat_indices], self.seat_low[groups],
                           self.seat_high[groups], self.seat_z[groups]).masked_fill(~self.have_seat[groups], 0.)
        triangles = vertices[:, self.bar_faces]
        midpoints = (triangles + triangles.roll(-1, dims=2)) * .5
        surface = torch.cat((vertices, midpoints.flatten(1, 2), triangles.mean(dim=2)), dim=1)
        low, high = self.bar_boxes[groups].unbind(dim=2)
        bar = _bar_slack(surface, low, high, self.bar_valid[groups])
        return torch.stack((floor, planted, seat, bar), dim=1)
