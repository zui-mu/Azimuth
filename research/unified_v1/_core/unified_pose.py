"""Frozen inference subset of unified_pose.py."""

import torch

from torch import nn

from torch.nn import functional as F

from .geometry_pose_net import triangulate_joints

from .pose_net import CAMERA_FEATURES, OUTPUT_DIM

from .pose_train import EVAL_JOINTS

def heatmap_centers(heatmaps):
    height, width = heatmaps.shape[-2:]
    probs = heatmaps.flatten(-2).softmax(-1).unflatten(-1, (height, width))
    x = (torch.arange(width, dtype=probs.dtype, device=probs.device) + 0.5) / width
    y = (torch.arange(height, dtype=probs.dtype, device=probs.device) + 0.5) / height
    return torch.stack(((probs.sum(-2) * x).sum(-1), (probs.sum(-1) * y).sum(-1)), dim=-1)

class UnifiedPose(nn.Module):
    """Train the shared image encoder and a single full-body regressor jointly."""

    def __init__(self, *, formal=False, foot_evidence=False):
        super().__init__()
        joints = len(EVAL_JOINTS)
        self.encoder = nn.Sequential(nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(), nn.Conv2d(24, 40, 3, stride=2, padding=1), nn.GroupNorm(4, 40), nn.SiLU(), nn.Conv2d(40, 48, 3, padding=1), nn.GroupNorm(4, 48), nn.SiLU())
        self.heatmaps = nn.Conv2d(48, joints, 1)
        self.context = None
        if formal:
            self.context = nn.Sequential(nn.Conv2d(48, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(), nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(4, 64), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(4, 64), nn.SiLU(), nn.Conv2d(64, joints, 1))
            self.trust = nn.Sequential(nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 1))
        self.view = nn.Sequential(nn.AdaptiveAvgPool2d((5, 7)), nn.Flatten(), nn.Linear(48 * 5 * 7, 128), nn.LayerNorm(128), nn.SiLU())
        self.visibility = nn.Linear(128, joints)
        self.camera_view = nn.Sequential(nn.Linear(128 + CAMERA_FEATURES, 128), nn.SiLU())
        self.furniture = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        fused_size = 128 * 2 + 48 + 6 + joints * 4
        self.regressor = nn.Sequential(nn.Linear(fused_size, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, OUTPUT_DIM))
        self.foot_evidence = foot_evidence
        if foot_evidence:
            self.foot_heatmaps = nn.Sequential(nn.Conv2d(48, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 4, 1))
            self.foot_visibility = nn.Linear(128, 4)
            self.foot_integration = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, fused_size))
            nn.init.zeros_(self.foot_integration[-1].weight)
            nn.init.zeros_(self.foot_integration[-1].bias)

    def forward(self, images, cameras, boxes, box_mask, supports):
        batch, views = images.shape[:2]
        spatial = self.encoder(images.flatten(0, 1))
        features = self.view(spatial).reshape(batch, views, -1)
        maps = self.heatmaps(spatial)
        if self.context is not None:
            maps = maps + F.interpolate(self.context(spatial), maps.shape[-2:], mode='bilinear', align_corners=False)
        heatmaps = maps.unflatten(0, (batch, views))
        pixels = heatmap_centers(heatmaps)
        visibility = self.visibility(features)
        view_features = self.camera_view(torch.cat((features, cameras), dim=-1))
        confidence = visibility.sigmoid()
        trust = 1.0
        center = view_features.mean(dim=1, keepdim=True)
        observations = {'heatmap_logits': heatmaps, 'pixels': pixels, 'confidence_logits': visibility}
        if self.context is not None:
            trust_logits = self.trust(torch.cat((view_features, (view_features - center).abs()), dim=-1))
            trust = trust_logits.sigmoid().clamp_min(0.02)
            confidence = confidence * trust
            center = (view_features * trust).sum(dim=1, keepdim=True) / trust.sum(dim=1, keepdim=True)
            observations['trust_logits'] = trust_logits.squeeze(-1)
        points, valid = triangulate_joints(pixels, cameras, confidence)
        observed = torch.cat((points.clamp(-2.0, 2.0), valid[..., None].to(points.dtype)), dim=-1)
        encoded_boxes = self.furniture(boxes).masked_fill(~box_mask[..., None], -torch.inf)
        fused = torch.cat((center[:, 0], view_features.amax(dim=1), encoded_boxes.amax(dim=1), supports, observed.flatten(1)), dim=-1)
        if self.foot_evidence:
            foot_maps = self.foot_heatmaps(spatial).unflatten(0, (batch, views))
            foot_pixels = heatmap_centers(foot_maps)
            foot_visibility = self.foot_visibility(features)
            xyz, usable = triangulate_joints(foot_pixels, cameras, foot_visibility.sigmoid() * trust)
            observations['foot'] = dict(heatmap_logits=foot_maps, pixels=foot_pixels, confidence_logits=foot_visibility, xyz=xyz, valid=usable, base_features=fused)
            return (self.pose_with_foot_evidence(fused, xyz, usable, supports[:, 0]), observations)
        return (self.regressor(fused), observations)

    def pose_with_foot_evidence(self, features, xyz, valid, floor):
        geometry = torch.cat((xyz[..., :2], xyz[..., 2:] - floor[:, None, None]), dim=-1)
        geometry = torch.where(valid[..., None], geometry.clamp(-1.5, 1.5), 0.0)
        packed = torch.cat((geometry * 4.0, valid[..., None]), -1).flatten(1)
        return self.regressor(features + self.foot_integration(packed))
