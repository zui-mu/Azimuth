"""Frozen inference subset of c1_model.py."""

import torch

from torch import nn

from .collision import _body_regions

from .mesh_training import _BodySubset

from .unified_kinematic import ANKLES, HIPS, KNEES, LegDecoder

from .unified_sole_transfer import SoleTransfer

from .contact_model import STATS, UnifiedContactPose

FLOOR_MARGIN_M = 0.001

PLANTED_STATION_BAND_M = (0.002, 0.004)

MAX_PLANTED_SHIFT_M = 0.004

SEAT_TARGET_M = 0.0015

MAX_SEAT_STEP_M = 0.01

FLOOR_MODES = ('per_station', 'common')

SIDES = ('left', 'right')

def floor_constrain(stations, floor, floor_mode, *, clearance_m=FLOOR_MARGIN_M):
    """Bound station height above the floor, optionally preserving each foot's slope."""
    if stations.ndim != 3 or stations.shape[1:] != (4, 3) or floor.shape != (len(stations),):
        raise ValueError('Expected four stations [B, 4, 3] and one floor level [B]')
    if floor_mode not in FLOOR_MODES:
        raise ValueError(f'Unsupported floor mode {floor_mode!r}')
    feet = stations.reshape(-1, 2, 2, 3)
    height = feet[..., 2]
    raise_by = (floor[:, None, None] + clearance_m - height).relu()
    if floor_mode == 'common':
        raise_by = raise_by.amax(dim=-1, keepdim=True)
    return torch.cat((feet[..., :2], (height + raise_by).unsqueeze(-1)), dim=-1).reshape_as(stations)

def planted_height_shift(heights, floor, probability):
    """One soft per-foot adjustment toward station heights consistent with planted skin."""
    lowest = heights.amin(dim=-1) - floor[:, None]
    low, high = PLANTED_STATION_BAND_M
    delta = (low - lowest).relu() - (lowest - high).relu()
    return delta.clamp(-MAX_PLANTED_SHIFT_M, MAX_PLANTED_SHIFT_M) * probability

def seat_gap(positions, supports):
    """Get a signed minimum of posed posterior regions inside the CAD footprint."""
    xy = positions[..., :2]
    low, high = (supports[:, [2, 4]], supports[:, [3, 5]])
    inside = ((xy >= low[:, None]) & (xy <= high[:, None])).all(dim=-1)
    valid = inside.any(dim=1) & (low < high).all(dim=1)
    vertical = positions[..., 2] - supports[:, 1, None]
    lower = vertical.masked_fill(~inside, torch.inf).amin(dim=1)
    return (torch.where(valid, lower, 0.0), valid)

class _Regions(nn.Module):
    """Skin only the exact contact vertices with the official SMPL-X implementation."""

    def __init__(self, body):
        super().__init__()
        original = _body_regions(body.template)
        ids = {(side, part): torch.as_tensor(original[side][part], dtype=torch.long, device=body.template.device) for side in SIDES for part in ('seat', 'heel', 'forefoot')}
        if any((not len(region) for region in ids.values())):
            raise ValueError('Expected all posterior seat and plantar regions from the neutral template')
        order = torch.cat(tuple(ids.values())).unique(sorted=True)
        self.skin = _BodySubset(body, order)
        seats = torch.cat([ids[side, 'seat'] for side in SIDES]).unique(sorted=True)
        self.seat_skin = _BodySubset(body, seats)
        for skin in (self.skin, self.seat_skin):
            for name, value in tuple(skin.named_buffers(recurse=False)):
                skin.register_buffer(name, value, persistent=False)
        self.register_buffer('seat', torch.searchsorted(order, seats), persistent=False)
        self.sole_names = tuple((f'{side}_{part}' for side in SIDES for part in ('heel', 'forefoot')))
        for side in SIDES:
            for part in ('heel', 'forefoot'):
                index = torch.searchsorted(order, ids[side, part])
                self.register_buffer(f'{side}_{part}', index, persistent=False)

    def forward(self, pose, translation):
        surface, _ = torch.vmap(self.skin)(pose, translation)
        return surface

    def seat_vertices(self, pose, translation):
        surface, _ = torch.vmap(self.seat_skin)(pose, translation)
        return surface

    def sole_minima(self, surface, floor):
        return torch.stack([surface.index_select(1, getattr(self, name))[..., 2].amin(dim=1) - floor for name in self.sole_names], dim=1)

class C1Pose(nn.Module):
    """Predict one 69-parameter pose, with bounded support feedback inside the forward pass."""

    def __init__(self, body, state):
        super().__init__()
        self.floor_mode = 'per_station'
        self.seat_gain = 1.15
        base = {name.removeprefix('base.'): value for name, value in state.items() if name.startswith('base.')}
        visual = {name.removeprefix('visual.'): value for name, value in base.items() if name.startswith('visual.')}
        self.base = UnifiedContactPose(dict(version=2, image_size=(160, 120), model_state=visual, **{name: base[name] for name in STATS}))
        self.transfer = SoleTransfer(*(state[f'transfer.{name}'].detach().clone() for name in ('center', 'scale', 'coefficients')))
        self.decoder = LegDecoder(body)
        self.regions = _Regions(body)
        features = 69 + 4 * 3 + 4 + 1
        self.plantar = nn.Sequential(nn.Linear(features, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 2 * 5))
        self.seat_control = nn.Linear(features, 1)
        self.register_buffer('leg_joints', torch.tensor([[joint in (HIPS[0], KNEES[0], ANKLES[0]), joint in (HIPS[1], KNEES[1], ANKLES[1])] for joint in range(55)], dtype=torch.bool), persistent=False)

    def checkpoint_stats(self):
        return self.base.checkpoint_stats()

    def _decode(self, pose, translation, target, frame, feet_use_decode):
        decoded, reachable = self.decoder(pose, translation, target, frame)
        joints_use_decode = (feet_use_decode[:, None] & self.leg_joints[None]).any(dim=-1)
        return (torch.where(joints_use_decode[..., None], decoded, pose), reachable)
