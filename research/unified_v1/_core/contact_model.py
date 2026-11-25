"""Frozen inference subset of contact_model.py."""

import torch

from torch import nn

from torch.nn import functional as F

from .body import MODEL_TO_CHAIR

from .geometry_pose_net import triangulate_joints

from .unified_pose import UnifiedPose, heatmap_centers

from .unified_study import geometry_inputs

SIDES = ('left', 'right')

STATS = ('target_mean', 'target_scale', 'fixed_pose')

EVIDENCE_FIELDS = {'foot': ('foot_xyz_m', 'foot_m'), 'hand': ('hand_xyz_m', 'hand_m'), 'palm_normal': ('palm_normal',), 'pelvis': ('pelvis_z_m',)}

PART_DOFS = {'left_foot': (1, 4, 7, 10), 'right_foot': (2, 5, 8, 11), 'left_hand': (13, 16, 18, 20), 'right_hand': (14, 17, 19, 21), 'pelvis': (0, 3, 6, 9)}

def contact_geometry_inputs(asset, count, device):
    """Keep the original six CAD support scalars and append two signed top surfaces."""
    boxes, box_mask, supports = geometry_inputs(asset, count, device)
    rails = []
    for side in SIDES:
        rail = asset.get('armrests', {}).get(side)
        rails.extend([0.0] * 6 if rail is None else [rail['x'][0], rail['y'][0], rail['x'][1], rail['y'][1], rail['z'], 1.0])
    extended = torch.cat((supports, supports.new_tensor(rails).expand(count, -1)), dim=1)
    return (boxes, box_mask, extended)

class _SharedVisual(UnifiedPose):
    """Expose the v2 regressor input while preserving its trajectory at step zero."""

    def forward(self, images, cameras, boxes, box_mask, supports):
        batch, views = images.shape[:2]
        spatial = self.encoder(images.flatten(0, 1))
        features = self.view(spatial).reshape(batch, views, -1)
        maps = self.heatmaps(spatial)
        maps = maps + F.interpolate(self.context(spatial), maps.shape[-2:], mode='bilinear', align_corners=False)
        heatmaps = maps.unflatten(0, (batch, views))
        pixels = heatmap_centers(heatmaps)
        visibility = self.visibility(features)
        view_features = self.camera_view(torch.cat((features, cameras), dim=-1))
        confidence = visibility.sigmoid()
        center = view_features.mean(dim=1, keepdim=True)
        trust_logits = self.trust(torch.cat((view_features, (view_features - center).abs()), dim=-1))
        trust = trust_logits.sigmoid().clamp_min(0.02)
        confidence = confidence * trust
        center = (view_features * trust).sum(dim=1, keepdim=True) / trust.sum(dim=1, keepdim=True)
        points, valid = triangulate_joints(pixels, cameras, confidence)
        observed = torch.cat((points.clamp(-2.0, 2.0), valid[..., None].to(points.dtype)), dim=-1)
        encoded_boxes = self.furniture(boxes).masked_fill(~box_mask[..., None], -torch.inf)
        fused = torch.cat((center[:, 0], view_features.amax(dim=1), encoded_boxes.amax(dim=1), supports, observed.flatten(1)), dim=-1)
        return (self.regressor(fused), dict(heatmap_logits=heatmaps, pixels=pixels, confidence_logits=visibility, trust_logits=trust_logits.squeeze(-1), fused=fused))

def _external_key(evidence, name):
    return next((key for key in EVIDENCE_FIELDS[name] if key in evidence), None)

def _external_geometry(evidence, name, reference, *, vector):
    shape = reference.shape[:-1] if vector else reference.shape
    key = _external_key(evidence, name)
    if key is None:
        return (torch.zeros_like(reference), reference.new_zeros(shape))
    points = torch.as_tensor(evidence[key], device=reference.device, dtype=reference.dtype)
    if points.shape != reference.shape:
        raise ValueError(f'{key} must have shape {tuple(reference.shape)}')
    validity = torch.isfinite(points)
    if vector:
        validity = validity.all(dim=-1)
    valid_key = f'{name}_valid'
    if valid_key in evidence:
        supplied = torch.as_tensor(evidence[valid_key], device=reference.device)
        if supplied.shape != shape or supplied.dtype != torch.bool:
            raise ValueError(f'{valid_key} must be Boolean with shape {tuple(shape)}')
        validity = validity & supplied
    confidence = evidence.get(f'{name}_quality', evidence.get(f'{name}_confidence'))
    quality = torch.ones(shape, device=reference.device, dtype=reference.dtype)
    if confidence is not None:
        quality = torch.as_tensor(confidence, device=reference.device, dtype=reference.dtype)
        if quality.shape != shape:
            raise ValueError(f'{name}_quality must have shape {tuple(shape)}')
        quality = torch.nan_to_num(quality, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    if name == 'palm_normal':
        validity = validity & (points.norm(dim=-1) >= 1e-06)
    points = torch.where(validity[..., None] if vector else validity, points, 0.0)
    if name == 'palm_normal':
        points = F.normalize(points, dim=-1)
    return (points.detach(), (quality * validity).detach())

def _residual_head(input_dim, output_dim):
    head = nn.Sequential(nn.Linear(input_dim, 64), nn.SiLU(), nn.Linear(64, output_dim))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head

class UnifiedContactPose(nn.Module):
    """One SMPL-X output with optional observed geometry on the shared latent."""

    def __init__(self, base_checkpoint):
        super().__init__()
        if base_checkpoint['version'] != 2 or tuple(base_checkpoint['image_size']) != (160, 120):
            raise ValueError('Expected the calibrated 160×120 formal version 2 checkpoint')
        self.visual = _SharedVisual(formal=True)
        self.visual.load_state_dict(base_checkpoint['model_state'], strict=True)
        for key in STATS:
            self.register_buffer(key, base_checkpoint[key].detach().clone())
        width = 128
        self.shared = nn.Sequential(nn.Linear(self.visual.regressor[0].in_features, width), nn.LayerNorm(width), nn.SiLU())
        self.contact_head = nn.Linear(width, 45)
        self.global_residual = _residual_head(width, 69)
        sizes = dict(left_foot=16, right_foot=16, left_hand=46, right_hand=46, pelvis=3)
        self.part_residual = nn.ModuleDict()
        for name, joints in PART_DOFS.items():
            indices = [3 * joint + axis for joint in joints for axis in range(3)]
            if name == 'pelvis':
                indices += [66, 67, 68]
            self.register_buffer(f'{name}_indices', torch.tensor(indices, dtype=torch.long), persistent=False)
            self.part_residual[name] = _residual_head(width + sizes[name], len(indices))
        self.register_buffer('foot_prior', torch.tensor([[-0.12, 0.32, 0.02], [-0.14, 0.47, 0.02], [0.12, 0.32, 0.02], [0.14, 0.47, 0.02]]), persistent=False)
        self.register_buffer('hand_prior', torch.tensor([[[-0.24, 0.26, 0.29], [-0.24, 0.29, 0.27], [-0.22, 0.33, 0.27], [-0.26, 0.33, 0.27]], [[0.24, 0.26, 0.29], [0.24, 0.29, 0.27], [0.22, 0.33, 0.27], [0.26, 0.33, 0.27]]]), persistent=False)
        self.register_buffer('normal_prior', torch.tensor([0.0, 0.0, -1.0]), persistent=False)
        self.register_buffer('translation_up_axis', torch.tensor(MODEL_TO_CHAIR[2]), persistent=False)
        self.pelvis_hint_gain = nn.Parameter(torch.zeros(()))

    def checkpoint_stats(self):
        return {name: getattr(self, name) for name in STATS}

    def forward(self, images, cameras, boxes, box_mask, supports, evidence=None):
        evidence = {} if evidence is None else evidence
        if supports.shape[-1] not in (6, 18):
            raise ValueError('Expected six base supports with optional two armrest geometry rows')
        base, observations = self.visual(images, cameras, boxes, box_mask, supports[:, :6])
        context = self.shared(observations.pop('fused'))
        foot, hand, normal, pelvis, rail = self.contact_head(context).split((12, 24, 6, 1, 2), dim=-1)
        floor = supports[:, 0]
        seat = supports[:, 1]
        up = context.new_tensor([0.0, 0.0, 1.0])
        foot_relative = self.foot_prior + 0.15 * foot.reshape(-1, 4, 3)
        hand_relative = self.hand_prior + 0.15 * hand.reshape(-1, 2, 4, 3)
        foot = foot_relative + floor[:, None, None] * up
        hand = hand_relative + seat[:, None, None, None] * up
        normal = F.normalize(self.normal_prior + 0.75 * normal.reshape(-1, 2, 3), dim=-1)
        pelvis_relative = 0.2 + 0.1 * pelvis[:, 0]
        pelvis = seat + pelvis_relative
        signals = dict(foot=foot, hand=hand, palm_normal=normal, pelvis=pelvis)
        deltas, quality, points = ({}, {}, {})
        scales = dict(foot=0.04, hand=0.06, palm_normal=0.5, pelvis=0.03)
        for name, value in signals.items():
            vector = name != 'pelvis'
            point, weight = _external_geometry(evidence, name, value, vector=vector)
            deltas[name] = ((point - value) / scales[name]).clamp(-3.0, 3.0) * (weight[..., None] if vector else weight)
            quality[name], points[name] = (weight, point)
        rails = supports[:, 6:].reshape(-1, 2, 6) if supports.shape[1] == 18 else supports.new_zeros(len(images), 2, 6)
        rail_known = rails[..., 5]
        rail_gap = (hand[:, :, 1:, 2] - rails[..., 4, None]) * rail_known[..., None]
        palm_xy = hand[:, :, 1:, :2]
        rail_xy = ((rails[:, :, None, :2] - palm_xy).relu() + (palm_xy - rails[:, :, None, 2:4]).relu()) * rail_known[..., None, None]
        foot_anchor_gap = (points['foot'][..., 2] - floor[:, None]).clamp(-0.15, 0.15) * quality['foot']
        features = {}
        for index, side in enumerate(SIDES):
            feet = slice(2 * index, 2 * index + 2)
            features[f'{side}_foot'] = torch.cat(((foot_relative[:, feet] * 4.0).flatten(1), deltas['foot'][:, feet].flatten(1), quality['foot'][:, feet], foot_anchor_gap[:, feet] * 5.0), dim=-1)
            features[f'{side}_hand'] = torch.cat(((hand_relative[:, index] * 3.0).flatten(1), normal[:, index], deltas['hand'][:, index].flatten(1), deltas['palm_normal'][:, index], quality['hand'][:, index], quality['palm_normal'][:, index:index + 1], rail[:, index:index + 1].sigmoid(), rail_gap[:, index].clamp(-0.4, 0.4) * 5.0, rail_xy[:, index].clamp(0.0, 0.4).flatten(1) * 5.0, rail_known[:, index:index + 1]), dim=-1)
        features['pelvis'] = torch.stack((pelvis_relative * 4.0, deltas['pelvis'], quality['pelvis']), dim=-1)
        correction = self.global_residual(context)
        for name, values in features.items():
            offset = self.part_residual[name](torch.cat((context, values), dim=-1))
            correction = torch.index_add(correction, 1, getattr(self, f'{name}_indices'), offset)
        directional = (points['pelvis'] - pelvis).clamp(-0.025, 0.025) * quality['pelvis']
        gain = self.pelvis_hint_gain
        bounded_gain = gain + (gain.clamp(0.0, 0.45) - gain).detach()
        directional = directional * bounded_gain
        translation = directional[:, None] * self.translation_up_axis / self.target_scale[-3:]
        correction = torch.cat((correction[:, :-3], correction[:, -3:] + translation), dim=-1)
        raw = base + correction
        observations.update(base_raw=base, pose_residual=correction, evidence_quality=quality, signed_clearances_m=dict(foot_floor=foot_relative[..., 2], observed_foot_floor=foot_anchor_gap, palm_rail=rail_gap, rail_known=rail_known.bool()), contact=dict(foot_xyz_m=foot, hand_xyz_m=hand, palm_normal=normal, pelvis_z_m=pelvis, pelvis_relative_seat_m=pelvis_relative, rail_logits=rail))
        return (raw, observations)
