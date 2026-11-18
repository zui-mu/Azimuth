"""Fuse calibrated arm observations into a residual on the SMPL-X pose prior."""

import torch
from torch import nn
from torch.nn import functional as F

from azimuth.training.pose_net import OUTPUT_DIM
from azimuth.training.upper_body_net import JOINT_NAMES as ARM_JOINT_NAMES, decode_pixels


@torch.no_grad()
def infer_landmarks(locator, images):
    """Decode a frozen single-image locator on B×V normalized RGB images."""
    if images.ndim != 5 or images.shape[2] != 3:
        raise ValueError('Expected normalized RGB observations shaped B×V×3×H×W')
    pixels, confidence = [], []
    for batch in images.flatten(0, 1).split(48):
        logits, visibility = locator(batch)
        pixels.append(decode_pixels(logits))
        confidence.append(visibility.sigmoid())
    shape = images.shape[:2]
    return torch.cat(pixels).unflatten(0, shape), torch.cat(confidence).unflatten(0, shape)


class ArmPoseFusion(nn.Module):
    """Estimate a pose from prior-centred, confidence-weighted camera rays."""

    def __init__(self, mean_joints):
        super().__init__()
        mean_joints = torch.as_tensor(mean_joints)
        if mean_joints.shape != (len(ARM_JOINT_NAMES), 3) or not torch.isfinite(mean_joints).all():
            raise ValueError('Expected six finite chair-frame mean joints')
        self.register_buffer('mean_joints', mean_joints.detach().clone().to(torch.float32))
        self.head = nn.Sequential(nn.Linear(len(ARM_JOINT_NAMES) * 8, 96), nn.SiLU(),
                                  nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, OUTPUT_DIM))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def evidence(self, pixels, confidence, cameras):
        """Solve robust chair-frame offsets without depending on view order."""
        if (pixels.ndim != 4 or pixels.shape[-2:] != (len(ARM_JOINT_NAMES), 2)
                or confidence.shape != pixels.shape[:-1]
                or cameras.shape != (*pixels.shape[:2], 16)):
            raise ValueError('Expected B×V×6×2 image points, B×V×6 confidence and B×V×16 cameras')
        valid = torch.isfinite(pixels).all(-1) & torch.isfinite(confidence)
        valid &= ((pixels >= 0.) & (pixels < 1.)).all(-1) & (confidence >= .2)
        focal = cameras[:, :, None, 12:14]
        centre = cameras[:, :, None, 14:16]
        pixels = torch.where(valid[..., None], pixels, centre)
        xy = (pixels - centre) / focal
        local_rays = torch.cat((xy, torch.ones_like(xy[..., :1])), dim=-1)
        rotation = cameras[..., :9].reshape(*cameras.shape[:2], 3, 3)
        translation = cameras[..., 9:12]
        direction = F.normalize(torch.einsum('bvcd,bvjc->bvjd', rotation, local_rays), dim=-1)
        origin = -torch.einsum('bvcd,bvc->bvd', rotation, translation)
        identity = torch.eye(3, dtype=pixels.dtype, device=pixels.device)
        projector = identity - direction[..., :, None] * direction[..., None, :]
        to_origin = origin[:, :, None] - self.mean_joints
        ray_offset = (projector @ to_origin[..., None]).squeeze(-1)
        reliability = torch.where(valid, confidence.clamp(0., 1.).square(), 0.)
        def solve(weights):
            # Prior-centred ridge bounds the depth update for even a single camera.
            mass = weights.sum(dim=1, keepdim=True).clamp_min(1.)
            weights = weights / mass
            normal = (projector * weights[..., None, None]).sum(dim=1) + .10 * identity
            target = (ray_offset * weights[..., None]).sum(dim=1)
            delta = torch.linalg.solve(normal, target[..., None]).squeeze(-1)
            return delta, target

        delta, _ = solve(reliability)
        error = ((projector @ delta[:, None, ..., None]).squeeze(-1) - ray_offset).norm(dim=-1)
        # Keep rays with moderate disagreement and gradually reduce influence from outliers.
        robust = reliability * (.075 / error.clamp_min(.075))
        delta, projected = solve(robust)
        mean_error = (robust * error).sum(dim=1) / robust.sum(dim=1).clamp_min(1.)
        features = torch.cat((2. * (delta / .20).tanh(), 2. * (projected / .20).tanh(),
                              (mean_error / .15).tanh()[..., None], robust.mean(dim=1)[..., None]), dim=-1)
        return {'delta_m': delta, 'features': features, 'supported': valid.any(dim=(1, 2))}

    def forward(self, pixels, confidence, cameras):
        information = self.evidence(pixels, confidence, cameras)
        normalized = 3. * (self.head(information['features'].flatten(start_dim=1)) / 3.).tanh()
        return torch.where(information['supported'][:, None], normalized, 0.)
