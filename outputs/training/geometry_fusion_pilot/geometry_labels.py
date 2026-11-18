"""Geometry-based visibility targets for the calibrated SMPL-X training views."""

import torch

from azimuth.training.pose_train import EVAL_JOINTS


# Joint IDs, conservative capsule radius in metres, and adjacent joints exempt
# from that capsule. The landmark is an internal joint centre, so its own skin
# and the segments attached to it do not count as occluders.
_LIMB_CAPSULES = (
    (0, 12, 0.110, (1, 2, 16, 17)),  # torso
    (16, 17, 0.062, (0,)),           # shoulder girdle
    (16, 18, 0.036, ()),
    (17, 19, 0.036, ()),
    (18, 20, 0.028, ()),
    (19, 21, 0.028, ()),
    (1, 4, 0.060, (0,)),
    (2, 5, 0.060, (0,)),
    (4, 7, 0.039, ()),
    (5, 8, 0.039, ()),
    (7, 10, 0.028, ()),
    (8, 11, 0.028, ()),
)


def _box_occlusion(origins, rays, bounds):
    """Test camera-to-joint segments against the chair's solid boxes."""
    if not bounds:
        return torch.zeros_like(rays[..., 0], dtype=torch.bool)
    minimum, maximum = torch.as_tensor(bounds, device=rays.device, dtype=rays.dtype).unbind(1)
    origins = origins.unsqueeze(-2)
    rays = rays.unsqueeze(-2)
    parallel = rays.abs() < 1e-8
    safe_rays = torch.where(parallel, 1.0, rays)
    t1 = (minimum - origins) / safe_rays
    t2 = (maximum - origins) / safe_rays
    enter = torch.where(parallel, -torch.inf, torch.minimum(t1, t2)).amax(-1)
    leave = torch.where(parallel, torch.inf, torch.maximum(t1, t2)).amin(-1)
    parallel_miss = (parallel & ((origins < minimum) | (origins > maximum))).any(-1)
    overlaps = (~parallel_miss) & (enter <= leave) & (leave >= 0.0) & (enter < 1.0 - 1e-5)
    return overlaps.any(-1)


def _segment_distance_squared(offset, ray, segment):
    """Closest distance between two finite segments with broadcast batch axes."""
    def dot(a, b):
        return (a * b).sum(-1)

    ray_square = dot(ray, ray)
    segment_square = dot(segment, segment)
    mixed = dot(ray, segment)
    offset_ray = dot(offset, ray)
    offset_segment = dot(offset, segment)
    denominator = ray_square * segment_square - mixed.square()

    def distance(t, u):
        difference = offset + t[..., None] * ray - u[..., None] * segment
        return difference.square().sum(-1)

    t = (mixed * offset_segment - segment_square * offset_ray) / denominator.clamp_min(1e-12)
    u = (ray_square * offset_segment - mixed * offset_ray) / denominator.clamp_min(1e-12)
    interior = (denominator > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    nearest = torch.where(interior, distance(t.clamp(0, 1), u.clamp(0, 1)), torch.inf)
    ray_square = ray_square.clamp_min(1e-12)
    segment_square = segment_square.clamp_min(1e-12)
    zero = torch.zeros_like(nearest)
    one = torch.ones_like(nearest)
    # A constrained minimum outside the interior lies on one of the four edges.
    nearest = torch.minimum(nearest, distance(zero, (offset_segment / segment_square).clamp(0, 1)))
    nearest = torch.minimum(nearest, distance(one, ((offset_segment + mixed) / segment_square).clamp(0, 1)))
    nearest = torch.minimum(nearest, distance((-offset_ray / ray_square).clamp(0, 1), zero))
    return torch.minimum(nearest, distance(((mixed - offset_ray) / ray_square).clamp(0, 1), one))


def _body_occlusion(joints, origins, rays):
    starts = [start for start, _, _, _ in _LIMB_CAPSULES]
    ends = [end for _, end, _, _ in _LIMB_CAPSULES]
    radii = rays.new_tensor([radius for _, _, radius, _ in _LIMB_CAPSULES])
    blocks_joint = torch.tensor(
        [[joint not in (start, end, *related) for start, end, _, related in _LIMB_CAPSULES]
         for joint in EVAL_JOINTS], device=rays.device, dtype=torch.bool,
    )
    first = joints[:, None, None, starts]
    segment = joints[:, None, None, ends] - first
    offsets = origins.unsqueeze(-2) - first
    # Do not label tissue close to the target joint centre as a foreground limb.
    length = torch.linalg.vector_norm(rays, dim=-1, keepdim=True)
    shortened_rays = rays * (1.0 - 0.03 / length.clamp_min(0.03))
    distance = _segment_distance_squared(offsets, shortened_rays.unsqueeze(-2), segment)
    return ((distance < radii.square()) & blocks_joint).any(-1)


@torch.no_grad()
def joint_visibility(joints, cameras, chair):
    """Return B×V×13 reliable-view flags for chair-space SMPL-X joints.

    Cameras use CrossedViews' flattened world-to-camera R, t and normalized
    fx, fy, cx, cy. Confidence targets combine frame inclusion, geometric chair
    occlusion and conservative limb capsules. They approximate occlusion and
    cannot resolve exact surface visibility or photometric detection quality.
    """
    if joints.ndim != 3 or joints.shape[1:] != (55, 3):
        raise ValueError("Expected B×55×3 SMPL-X joints")
    if cameras.ndim != 3 or cameras.shape[0] != joints.shape[0] or cameras.shape[-1] != 16:
        raise ValueError("Expected matching B×V×16 camera parameters")
    rotation = cameras[..., :9].reshape(*cameras.shape[:2], 3, 3)
    translation = cameras[..., 9:12]
    selected = joints[:, EVAL_JOINTS]
    local = selected[:, None] @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)
    depth = local[..., 2:3]
    pixels = (local[..., :2] / depth.clamp_min(1e-8) * cameras[..., None, 12:14]
              + cameras[..., None, 14:16])
    visible = (depth.squeeze(-1) > 1e-6) & ((pixels >= 0) & (pixels < 1)).all(-1)
    origin = -torch.einsum("bvji,bvj->bvi", rotation, translation)
    origin = origin.unsqueeze(-2)
    rays = selected[:, None] - origin
    boxes = [(box["min"], box["max"]) for box in chair["collision_boxes"]]
    return visible & ~_box_occlusion(origin, rays, boxes) & ~_body_occlusion(joints, origin, rays)
