"""One forward SMPL-X pose with optional local surfaces and contact cues."""
from pathlib import Path
from types import SimpleNamespace
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("support_margin_study")))
import margin_model as previous
from evidence_data import CAMERAS, FEATURES
from azimuth.collision import _body_regions
from azimuth.training.geometry_pose_net import project_joints, triangulate_joints
from azimuth.training.mesh_training import _BodySubset
from azimuth.training.pose_net import unpack_pose

MODES = ("A", "B", "C", "D")
INPUT_WIDTH = FEATURES + 30
MAX_BOXES = 16
GEOMETRY_WIDTH = 6 + 7 * MAX_BOXES
PARTS = (("left", "heel"), ("left", "forefoot"), ("right", "heel"), ("right", "forefoot"),
         ("left", "seat"), ("right", "seat"))


def asset_tensor(asset):
    seat = asset["seat_contact"]
    geometry = torch.zeros(GEOMETRY_WIDTH)
    geometry[:6] = torch.tensor([asset["floor_z"], seat["z"], seat["x"][0], seat["y"][0],
                                seat["x"][1], seat["y"][1]])
    features = geometry[6:].reshape(MAX_BOXES, 7)
    boxes = [box for box in asset["collision_boxes"] if box["name"] != "seat"]
    if len(boxes) > MAX_BOXES:
        raise ValueError(f"Expected at most {MAX_BOXES} non-seat furniture parts")
    for slot, box in zip(features, boxes):
        slot.copy_(torch.tensor([*box["min"], *box["max"], 1.]))
    return geometry


def append_geometry(tokens, asset):
    if tokens.shape[-1] != INPUT_WIDTH:
        raise ValueError(f"Expected {INPUT_WIDTH} RGB and landmark features per view")
    geometry = asset_tensor(asset).to(tokens)
    return torch.cat((tokens, geometry.expand(*tokens.shape[:-1], -1)), dim=-1)


def with_geometry(data):
    if data.tokens.shape[-1] != INPUT_WIDTH:
        raise ValueError("Append furniture after supplying the learned landmark observations")
    cache = {name: asset_tensor(asset) for name, asset in data.assets.items()}
    packed = torch.stack([cache[item["row"]["furniture"]] for item in data.items]).to(data.tokens)
    return SimpleNamespace(**dict(vars(data), tokens=torch.cat(
        (data.tokens, packed[:, None].expand(-1, data.tokens.shape[1], -1)), dim=-1)))


def local_geometry(points, geometry):
    """Return floor gap, seat offset, and nearby obstacle SDF plus surface direction."""
    floor = points[..., 2:3] - geometry[:, None, :1]
    seat_xy = points[..., :2]
    nearest = torch.maximum(geometry[:, None, 2:4], torch.minimum(geometry[:, None, 4:6], seat_xy))
    seat_z = points[..., 2:3] - geometry[:, None, 1:2]
    body = points[:, :, None, :]
    boxes = geometry[:, 6:].reshape(-1, MAX_BOXES, 7)
    low, high = boxes[:, None, :, :3], boxes[:, None, :, 3:6]
    nearest_box = torch.maximum(low, torch.minimum(high, body))
    external = nearest_box - body
    distances = torch.cat((body - low, high - body), dim=-1)
    inside_gap, face = distances.min(dim=-1)
    interior = (face[..., None] == torch.arange(3, device=points.device)).to(points) * (-inside_gap[..., None])
    interior += (face[..., None] - 3 == torch.arange(3, device=points.device)).to(points) * inside_gap[..., None]
    inside = inside_gap >= 0.
    signed = torch.where(inside, -inside_gap, external.norm(dim=-1))
    delta = torch.where(inside[..., None], interior, external)
    signed = signed.masked_fill(boxes[:, None, :, 6] == 0, torch.inf)
    closest, idx = signed.min(dim=-1)
    vec = delta.gather(2, idx[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    # Far obstacles contribute the same clipped distance and no direction.
    locality = (1. - closest.clamp_min(0.) / .18).clamp_min(0.)
    feature = torch.cat((floor, nearest - seat_xy, seat_z, closest[..., None], vec * locality[..., None]), dim=-1)
    return (feature / .05).clamp(-3.6, 3.6)


def _lowest(vertices):
    index = vertices[..., 2].argmin(dim=1)
    return vertices[torch.arange(len(vertices), device=vertices.device), index]


class ContactAnchors(nn.Module):
    def __init__(self, body):
        super().__init__()
        regions = _body_regions(body.template)
        ids = [torch.as_tensor(regions[side][part], device=body.template.device, dtype=torch.long)
               for side, part in PARTS]
        indices = torch.cat(ids).unique()
        self.skin = _BodySubset(body, indices)
        for i, group in enumerate(ids):
            self.register_buffer(f"part_{i}", torch.searchsorted(indices, group), persistent=False)

    def forward(self, pose, translation):
        vertices, joints = torch.vmap(self.skin)(pose, translation)
        soles_and_seat = torch.stack([_lowest(vertices[:, getattr(self, f"part_{i}")]) for i in range(6)], dim=1)
        knees = joints[:, (4, 5)]
        shins = .5 * (knees + joints[:, (7, 8)])
        return torch.cat((soles_and_seat, knees, shins), dim=1)


class ContactHead(nn.Module):
    def __init__(self, input_width, slots):
        super().__init__()
        width = 128
        self.encode = nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU())
        self.state = nn.Linear(width, 4)
        self.anchor_delta = nn.Linear(width, 6 * 3)
        self.pose = nn.Linear(width + 4 + 6 * 3, slots)
        for layer in (self.state, self.anchor_delta, self.pose):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, source, anchors, feed_contact):
        latent = self.encode(source)
        logits = self.state(latent)
        relocation = self.anchor_delta(latent).unflatten(-1, (6, 3))
        target = anchors + .05 * relocation
        if feed_contact:
            feedback = torch.cat((logits.sigmoid() - .5, relocation.flatten(1).clamp(-6., 6.)), dim=-1)
        else:
            feedback = torch.zeros_like(latent[:, :22])
        updates = self.pose(torch.cat((latent, feedback), dim=-1))
        return updates, logits, target


class ContactPose(nn.Module):
    def __init__(self, previous, body, norm, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Expected one of {MODES}, got {mode}")
        self.mode = mode
        self.previous = previous.requires_grad_(False).eval()
        self.anchor_points = ContactAnchors(body)
        for name in ("mean", "scale", "fixed"):
            self.register_buffer(name, torch.as_tensor(norm[name]), persistent=False)
        self.register_buffer("indices", previous.indices, persistent=False)
        self.head = ContactHead(69 + 30 + 10 + 10 + 10 + 6 + 80, len(self.indices))

    @torch.no_grad()
    def evidence(self, tokens):
        rgb = tokens[..., :INPUT_WIDTH]
        initial = self.previous(rgb)
        xy = rgb[..., FEATURES:FEATURES+20].unflatten(-1, (10, 2))
        confidence = rgb[..., FEATURES+20:].clamp(0., 1.)
        camera = rgb[..., CAMERAS]
        reliable = confidence.masked_fill(confidence < .20, 0.)
        xyz, valid = triangulate_joints(xy, camera, reliable)
        projection, _ = project_joints(xyz, camera)
        error = ((projection - xy).norm(dim=-1) * reliable).sum(dim=1) / reliable.sum(dim=1).clamp_min(.01)
        q, t = unpack_pose(initial * self.scale + self.mean, self.fixed)
        points = self.anchor_points(q, t)
        if self.mode != "A":
            geom = local_geometry(points, tokens[:, 0, INPUT_WIDTH:]).flatten(1)
        else:
            geom = initial.new_zeros((len(initial), 80))
        extras = torch.cat((xyz.clamp(-1., 1.).flatten(1) * 3., valid.float(),
                            reliable.mean(dim=1), (error * 6.).clamp(0., 4.).masked_fill(~valid, 0.),
                            rgb[:, 0, FEATURES-6:FEATURES], geom), dim=-1)
        return initial, extras, points[:, :6]

    def predict(self, tokens):
        if tokens.shape[-1] != INPUT_WIDTH + GEOMETRY_WIDTH:
            raise ValueError("ContactPose requires its registered furniture geometry in the view tokens")
        initial, extras, anchors = self.evidence(tokens)
        update, logits, targets = self.head(torch.cat((initial, extras), dim=-1), anchors, self.mode == "D")
        return initial.index_add(1, self.indices, update), logits, targets

    def forward(self, tokens):
        return self.predict(tokens)[0]


@torch.no_grad()
def contact_targets(data):
    """Use the reference mesh only to label regions and points for training."""
    points = data.surfaces.new_zeros((len(data.items), 6, 3))
    valid = torch.ones(len(data.items), 6, dtype=torch.bool, device=data.surfaces.device)
    gaps = data.surfaces.new_zeros((len(data.items), 4))
    for ordinal, widget in enumerate(data.widgets):
        mesh = getattr(widget, "base", widget)
        active = data.groups == ordinal
        surface = data.surfaces[active]
        for i, (side, part) in enumerate(PARTS):
            region = surface[:, getattr(mesh, f"{side}_{part}")]
            if part == "seat":
                xy = region[..., :2]
                inside = ((xy >= mesh.seat_low) & (xy <= mesh.seat_high)).all(dim=-1)
                valid[active, i] = inside.any(dim=-1)
                z = region[..., 2].masked_fill(~inside, torch.inf)
                selection = z.argmin(dim=1)
                selected = region[torch.arange(len(region), device=region.device), selection]
            else:
                selected = _lowest(region)
                gaps[active, i] = selected[:, 2] - mesh.floor_z
            points[active, i] = selected
    positive = (gaps >= -.00011) & (gaps <= .004)
    negative = gaps >= .010
    return positive.to(points), positive | negative, points, valid


def contact_loss(logits, anchors, targets):
    flags, usable, points, valid = targets
    binary = F.binary_cross_entropy_with_logits(logits, flags, reduction="none")
    positive = usable & (flags > 0.)
    negative = usable & ~positive
    classified = ((binary * positive).sum() / positive.sum().clamp_min(1)
                  + (binary * negative).sum() / negative.sum().clamp_min(1)) * .5
    position = F.smooth_l1_loss(anchors / .04, points / .04, beta=.4, reduction="none").mean(dim=-1)
    return .30 * classified + .30 * (position * valid).sum() / valid.sum().clamp_min(1)
