"""Differentiable regional hand, finger and forearm contact supervision."""

import torch
from torch import nn
from torch.nn import functional as F

from azimuth.prediction.unified._core.body import JOINT_INDEX


SIDES = ("left", "right")
PATCHES = ("heel", "radial", "ulnar")
COLLISION_SCALE_M = .008
CLEARANCE_SLOP_M = .0005


def box_clearance(points, low, high):
    """Signed Euclidean distance to axis-aligned solid CAD boxes."""
    distance = torch.maximum(low - points, points - high)
    return distance.clamp_min(0.).norm(dim=-1) + distance.amax(dim=-1).clamp_max(0.)


def separation_loss(gap, minimum, scale=COLLISION_SCALE_M):
    """One-sided separation with exactly zero gradient on the safe side."""
    return ((minimum - gap).relu() / scale).square()


def spaced(indices, cap):
    if not len(indices):
        raise ValueError("Cannot sample an empty SMPL-X region")
    if len(indices) <= cap:
        return indices
    choose = torch.linspace(0, len(indices) - 1, cap, device=indices.device).long()
    return indices[choose]


def mesh_lookup(mesh, ids):
    positions = torch.searchsorted(mesh.vertex_indices, ids)
    if bool((positions >= len(mesh.vertex_indices)).any()) or not torch.equal(mesh.vertex_indices[positions], ids):
        raise ValueError("The MeshTraining extra indices must include UpperSurfaceContact.extra_indices")
    return positions


def normals(triangles):
    edges = triangles[..., 1:, :] - triangles[..., :1, :]
    return F.normalize(torch.linalg.cross(edges[..., 0, :], edges[..., 1, :]), dim=-1)


def signed_plane(points, triangle):
    center = triangle.mean(dim=-2)
    return ((points - center) * normals(triangle)).sum(dim=-1)


def gather_faces(triangles, nearest):
    batch = torch.arange(len(triangles), device=triangles.device)[:, None]
    return triangles[batch, nearest]


def nearest_faces(points, triangles, *, prefer_top=False):
    centers = triangles.mean(dim=-2)
    distances = torch.cdist(points.detach(), centers.detach())
    if prefer_top:
        top = normals(triangles.detach())[..., 2] > .15
        allowed = top | ~top.any(dim=1, keepdim=True)
        distances = distances.masked_fill(~allowed[:, None], torch.inf)
    return distances.min(dim=-1)


def push_out(points, reference_points, faces, reference_faces):
    """Lateral-gated proxy for skin intrusion into a sampled regional surface."""
    radius, closest = nearest_faces(points, faces)
    current = gather_faces(faces, closest)
    original = gather_faces(reference_faces, closest)
    distance = signed_plane(points, current)
    reference_distance = signed_plane(reference_points, original)
    # Sparse face planes can assign negative distance to a valid reference vertex next to a curved edge.
    floor = reference_distance.clamp(max=0.) - CLEARANCE_SLOP_M
    local = (radius <= .055) & (normals(current.detach()).norm(dim=-1) > .5)
    values = separation_loss(distance, floor).masked_fill(~local, 0.)
    return .5 * (values.mean() + values.amax(dim=1).mean())


def reference_thigh_gap(centers, truth, faces, reference_faces):
    _, choice = nearest_faces(truth, reference_faces, prefer_top=True)
    match = gather_faces(faces, choice)
    reference_match = gather_faces(reference_faces, choice)
    actual_gap = signed_plane(centers, match)
    reference_gap = signed_plane(truth, reference_match)
    center_loss = F.smooth_l1_loss(actual_gap / .008, reference_gap / .008)
    penetration = separation_loss(actual_gap, reference_gap.clamp(max=0.) - CLEARANCE_SLOP_M).mean()
    offset = F.smooth_l1_loss((centers - match.mean(-2)) / .020, (truth - reference_match.mean(-2)) / .020)
    return center_loss + .50 * penetration + .25 * offset


def patch_normals(points):
    return F.normalize(torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), dim=-1)


def rail_loss(predicted, reference, rail):
    low = predicted.new_tensor([rail["x"][0], rail["y"][0]])
    high = predicted.new_tensor([rail["x"][1], rail["y"][1]])
    height = predicted.new_tensor(rail["z"])
    target = reference[..., 2] - height
    actual = predicted[..., 2] - height
    height_error = F.smooth_l1_loss(actual / .008, target / .008)
    penetration = separation_loss(actual, target.clamp(max=0.) - CLEARANCE_SLOP_M).mean()
    outside = (low - predicted[..., :2]).relu() + (predicted[..., :2] - high).relu()
    true_outside = (low - reference[..., :2]).relu() + (reference[..., :2] - high).relu()
    footprint = ((outside - true_outside - .002).relu() / .01).square().mean()
    return height_error + .50 * penetration + .25 * footprint


def rail_boxes(asset, like):
    boxes = [box for box in asset["collision_boxes"]
             if "armrest" in box["name"].lower() or "rail" in box["name"].lower()]
    if not boxes:
        return None
    return (like.new_tensor([box["min"] for box in boxes]), like.new_tensor([box["max"] for box in boxes]))


def rail_intrusion(points, reference, boxes):
    low, high = boxes
    actual = box_clearance(points[..., None, :], low, high)
    target = box_clearance(reference[..., None, :], low, high).clamp(min=-.002, max=0.) - CLEARANCE_SLOP_M
    values = separation_loss(actual, target)
    worst = values.flatten(1).amax(dim=-1)
    return .5 * (values.mean() + worst.mean())


def rail_negative(predicted, reference, rail):
    low = predicted.new_tensor([rail["x"][0], rail["y"][0], rail["z"] - .010])
    high = predicted.new_tensor([rail["x"][1], rail["y"][1], rail["z"]])
    measured = box_clearance(predicted, low, high)
    margin = box_clearance(reference, low, high).clamp(0., .012)
    return separation_loss(measured, margin - CLEARANCE_SLOP_M).mean()


class UpperSurfaceContact(nn.Module):
    """Use SMPL-X skinning regions to train contact and one-sided separation."""

    def __init__(self, body, palm_regions):
        super().__init__()
        weights = body.weights.detach()
        template = body.template.detach()
        triangles = torch.as_tensor(body.faces, dtype=torch.long, device=weights.device)
        all_ids = []
        torso = weights[:, [0, 3, 6, 9, 12, 13, 14]].sum(dim=1) > .55
        torso_faces = spaced(triangles[torso[triangles].all(dim=-1)], 160)
        self.register_buffer("torso_faces", torso_faces)
        all_ids.append(torso_faces.flatten())
        for index, side in enumerate(SIDES):
            elbow = JOINT_INDEX[f"{side}_elbow"]
            wrist = JOINT_INDEX[f"{side}_wrist"]
            wrist_center, elbow_center = body.rest_joints[[wrist, elbow]]
            arm = wrist_center - elbow_center
            along = ((template - elbow_center) @ arm) / arm.square().sum()
            arm_weight = weights[:, [elbow, wrist]].sum(1)
            forearm = spaced(((arm_weight > .45) & (along >= .10) & (along < .85)).nonzero().flatten(), 40)

            fingers = list(range(25 + 15 * index, 40 + 15 * index))
            # Match HandGeometry: include every vertex predominantly weighted to the wrist or fingers.
            hand = (weights[:, [wrist, *fingers]].sum(dim=-1) > .5).nonzero().flatten()
            thigh_weight = weights[:, [1 + index, 4 + index]].sum(1) > .35
            thigh = spaced(triangles[thigh_weight[triangles].all(dim=-1)], 144)
            ids = [torch.as_tensor(palm_regions[side][part], dtype=torch.long, device=weights.device)
                   for part in PATCHES]
            if any(not len(region) for region in ids):
                raise ValueError(f"Empty palm patch on {side}")
            for name, region in (("hand", hand), ("forearm", forearm), ("thigh", thigh)):
                self.register_buffer(f"{side}_{name}", region)
                all_ids.append(region.flatten())
            for part, region in zip(PATCHES, ids, strict=True):
                self.register_buffer(f"{side}_{part}", region)
                all_ids.append(region)
        self.register_buffer("extra_indices", torch.cat(all_ids).unique(sorted=True))

    def palm(self, surface, mesh, side):
        return torch.stack([surface[:, mesh_lookup(mesh, getattr(self, f"{side}_{name}"))].mean(dim=1)
                            for name in PATCHES], dim=1)

    def loss(self, predicted, reference, mesh, asset, *, rail_contact, rail_known, thigh_contact, thigh_known=None):
        if predicted.ndim != 3 or predicted.shape != reference.shape or predicted.shape[1:] != (len(mesh.vertex_indices), 3):
            raise ValueError("Expected predicted/reference sampled meshes as [batch, vertices, 3]")
        labels = [rail_contact, rail_known, thigh_contact]
        if thigh_known is not None:
            labels.append(thigh_known)
        if any(value.dtype != torch.bool or value.shape != (len(predicted), 2) for value in labels):
            raise ValueError("Contact annotations and known masks must be Boolean [batch, left/right]")
        if bool((rail_contact & ~rail_known).any()) or (thigh_known is not None and bool((thigh_contact & ~thigh_known).any())):
            raise ValueError("A positive contact must be within the known label mask")
        zero = predicted.sum() * 0.
        reference = reference.detach()
        current_thigh, reference_thigh = {}, {}
        for side in SIDES:
            thigh = mesh_lookup(mesh, getattr(self, f"{side}_thigh"))
            current_thigh[side] = predicted[:, thigh]
            reference_thigh[side] = reference[:, thigh]
        torso = mesh_lookup(mesh, self.torso_faces)
        boxes = rail_boxes(asset, predicted)
        terms = dict(hand_thigh_clearance=zero, forearm_torso_clearance=zero,
                     hand_rail_clearance=zero, forearm_rail_clearance=zero,
                     palm_rail_positive=zero, palm_thigh_positive=zero,
                     palm_normal=zero, palm_rail_negative=zero)
        positive_thigh = thigh_contact if thigh_known is None else thigh_contact & thigh_known
        active_rail, active_thigh, active_normal, active_negative = 0, 0, 0, 0
        for index, side in enumerate(SIDES):
            hand = mesh_lookup(mesh, getattr(self, f"{side}_hand"))
            forearm = mesh_lookup(mesh, getattr(self, f"{side}_forearm"))
            palm = self.palm(predicted, mesh, side)
            target_palm = self.palm(reference, mesh, side)
            for other in SIDES:
                penalty = push_out(predicted[:, hand], reference[:, hand], current_thigh[other], reference_thigh[other])
                terms["hand_thigh_clearance"] = terms["hand_thigh_clearance"] + .25 * penalty
            terms["forearm_torso_clearance"] = terms["forearm_torso_clearance"] + .5 * push_out(
                predicted[:, forearm], reference[:, forearm], predicted[:, torso], reference[:, torso])
            if boxes is not None:
                terms["hand_rail_clearance"] = terms["hand_rail_clearance"] + .5 * rail_intrusion(
                    predicted[:, hand], reference[:, hand], boxes)
                terms["forearm_rail_clearance"] = terms["forearm_rail_clearance"] + .5 * rail_intrusion(
                    predicted[:, forearm], reference[:, forearm], boxes)
            thigh_mask = positive_thigh[:, index]
            rail_mask = rail_contact[:, index]
            normal_mask = thigh_mask | rail_mask
            if bool(thigh_mask.any()):
                terms["palm_thigh_positive"] = terms["palm_thigh_positive"] + reference_thigh_gap(
                    palm[thigh_mask], target_palm[thigh_mask],
                    current_thigh[side][thigh_mask], reference_thigh[side][thigh_mask])
                active_thigh += 1
            if bool(normal_mask.any()):
                a = patch_normals(palm[normal_mask])
                b = patch_normals(target_palm[normal_mask])
                terms["palm_normal"] = terms["palm_normal"] + (1. - (a * b).sum(dim=-1)).clamp_min(0.).mean()
                active_normal += 1
            top = asset.get("armrests", {}).get(side)
            if top is not None:
                negative = rail_known[:, index] & ~rail_mask
                if bool(rail_mask.any()):
                    terms["palm_rail_positive"] = terms["palm_rail_positive"] + rail_loss(
                        palm[rail_mask], target_palm[rail_mask], top)
                    active_rail += 1
                if bool(negative.any()):
                    terms["palm_rail_negative"] = terms["palm_rail_negative"] + rail_negative(
                        palm[negative], target_palm[negative], top)
                    active_negative += 1
        for name, active in (("palm_rail_positive", active_rail), ("palm_thigh_positive", active_thigh),
                             ("palm_normal", active_normal), ("palm_rail_negative", active_negative)):
            terms[name] = terms[name] / max(1, active)
        parts = dict(hand_thigh_clearance=1., forearm_torso_clearance=.8, hand_rail_clearance=1.,
                     forearm_rail_clearance=.8, palm_rail_positive=.8, palm_thigh_positive=1.,
                     palm_normal=.4, palm_rail_negative=.2)
        return sum(terms[name] * value for name, value in parts.items()), terms

    def forward(self, predicted, reference, mesh, asset, **labels):
        return self.loss(predicted, reference, mesh, asset, **labels)

