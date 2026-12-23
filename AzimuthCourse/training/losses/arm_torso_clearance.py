"""Differentiable forearm/hand-to-torso clearance supervision for Course-6.

Uses the full posed body mesh (10475 vertices) so torso triangles and arm
vertices match the exact collision geometry.  Candidate torso triangles are
selected under no_grad from the reference pose; the selected barycentric points
and local triangle frames are then applied to the predicted mesh so gradients
flow through the decoder's predicted arm/hand vertices.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

SIDES = ("left", "right")
PATCH_TORSO_JOINTS = [0, 3, 6, 9, 12, 13, 14]


def _closest_barycentric(points, triangles):
    """Closest point on triangles and barycentric coordinates.

    points: broadcastable [..., 3], triangles: broadcastable [..., 3, 3].
    Seven-region point-triangle closest-point construction (smooth tensor ops).
    """
    a, b, c = triangles[..., 0, :], triangles[..., 1, :], triangles[..., 2, :]
    ab, ac = b - a, c - a
    ap = points - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = points - b
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    cp = points - c
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    safe_denom = torch.where(denom.abs() > 1e-20, denom, torch.ones_like(denom))
    v = vb / safe_denom
    w = vc / safe_denom
    done = torch.zeros_like(d1, dtype=torch.bool)

    def set_bary(mask, value_v, value_w):
        nonlocal v, w, done
        mask = mask & ~done
        v = torch.where(mask, torch.as_tensor(value_v, dtype=v.dtype, device=v.device), v)
        w = torch.where(mask, torch.as_tensor(value_w, dtype=w.dtype, device=w.device), w)
        done = done | mask

    set_bary((d1 <= 0.0) & (d2 <= 0.0), 0.0, 0.0)
    set_bary((d3 >= 0.0) & (d4 <= d3), 1.0, 0.0)
    set_bary((d6 >= 0.0) & (d5 <= d6), 0.0, 1.0)
    ab_edge = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom_ab = torch.where((d1 - d3).abs() > 1e-20, d1 - d3, torch.ones_like(denom))
    set_bary(ab_edge, 1.0 - d1 / denom_ab, 0.0)
    ac_edge = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom_ac = torch.where((d2 - d6).abs() > 1e-20, d2 - d6, torch.ones_like(denom))
    set_bary(ac_edge, 0.0, d2 / denom_ac)
    bc_edge = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom_bc = (d4 - d3) + (d5 - d6)
    safe_bc = torch.where(denom_bc.abs() > 1e-20, denom_bc, torch.ones_like(denom))
    fraction_bc = torch.where(denom_bc.abs() > 1e-20, (d4 - d3) / safe_bc, torch.zeros_like(denom))
    set_bary(bc_edge, 1.0 - fraction_bc, fraction_bc)
    finite = torch.isfinite(v) & torch.isfinite(w)
    v = torch.where(finite, v, torch.zeros_like(v))
    w = torch.where(finite, w, torch.zeros_like(w))
    u = 1.0 - v - w
    bary = torch.stack((u, v, w), dim=-1)
    closest = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    distance_squared = ((closest - points) ** 2).sum(-1)
    tri_normal = torch.linalg.cross(ab, ac)
    valid = finite & (tri_normal.norm(dim=-1) > 1e-12)
    return bary, valid, distance_squared


def _pair_frames(triangles):
    a, b, c = triangles[..., 0, :], triangles[..., 1, :], triangles[..., 2, :]
    e1 = b - a
    normal = F.normalize(torch.linalg.cross(e1, c - a), dim=-1, eps=1e-8)
    t1 = e1 - (e1 * normal).sum(-1, keepdim=True) * normal
    t1 = F.normalize(t1, dim=-1, eps=1e-8)
    t2 = torch.linalg.cross(normal, t1)
    return torch.stack((t1, t2, normal), dim=-1)


class ArmTorsoClearance:
    """Reference-anchored local point-to-torso-surface clearance loss.

    Torso faces are all faces whose vertices are predominantly torso weighted.
    For each representative forearm/hand point the nearest allowed non-adjacent
    torso triangle is selected from a candidate pool under no_grad on the
    reference pose.  The same triangle and barycentric point are evaluated on
    the predicted full mesh; a reference local frame transfers the outside
    normal to the predicted torso frame.  No numpy operation touches predicted
    values, and no non-differentiable triangle intersection count is backwarded.
    """

    def __init__(self, body, contact=None, *, hand_cap=None, forearm_cap=None,
                 clearance_m=0.003, scale_m=0.005, topk=8, adjacency_hops=2,
                 candidate_faces=16, torso_threshold=0.55):
        self.body = body
        self.clearance_m = float(clearance_m)
        self.scale_m = float(scale_m)
        self.topk = int(topk)
        self.candidate_faces = int(candidate_faces)
        weights = body.weights.detach().cpu().numpy()
        template = body.template.detach().cpu().numpy()
        rest_joints = body.rest_joints.detach().cpu().numpy()
        faces_np = np.asarray(body.faces, dtype=np.int64)
        torso_vertex = weights[:, PATCH_TORSO_JOINTS].sum(axis=1) > float(torso_threshold)
        torso_faces = faces_np[torso_vertex[faces_np].all(axis=1)]
        if not len(torso_faces):
            raise ValueError("No torso faces found for arm-torso clearance")
        self.torso_faces = torch.as_tensor(torso_faces, dtype=torch.long)
        faces = body.faces
        adjacency = [[] for _ in range(int(body.template.shape[0]))]
        for a, b, c in faces:
            a, b, c = int(a), int(b), int(c)
            adjacency[a].append((b, c))
            adjacency[b].append((a, c))
            adjacency[c].append((a, b))
        adjacency = [set(flat for pair in items for flat in pair) for items in adjacency]

        def representative(ids, cap):
            ids = torch.as_tensor(np.asarray(ids, dtype=np.int64), dtype=torch.long).flatten()
            if not len(ids):
                raise ValueError("Empty forearm/hand region for arm-torso loss")
            if cap is not None and len(ids) > int(cap):
                choose = torch.linspace(0, len(ids) - 1, int(cap)).long()
                ids = ids[choose]
            return ids.unique(sorted=True)

        self.points = {}
        self.allowed = {}
        torso_np = np.asarray(torso_faces, dtype=np.int64)
        for side_index, side in enumerate(SIDES):
            elbow_j = 18 + side_index
            wrist_j = 20 + side_index
            fingers = list(range(25 + 15 * side_index, 40 + 15 * side_index))
            arm = rest_joints[wrist_j] - rest_joints[elbow_j]
            along = ((template - rest_joints[elbow_j]) @ arm) / float(arm @ arm)
            forearm_mask = (weights[:, [elbow_j, wrist_j]].sum(axis=1) > 0.45) & (along >= 0.10) & (along < 0.85)
            hand_mask = weights[:, [wrist_j, *fingers]].sum(axis=1) > 0.5
            forearm = representative(np.flatnonzero(forearm_mask), forearm_cap)
            hand = representative(np.flatnonzero(hand_mask), hand_cap)
            ids = torch.cat((forearm, hand)).unique(sorted=True)
            self.points[side] = ids
            allowed_np = np.zeros((len(ids), len(torso_np)), dtype=bool)
            for row, point in enumerate(ids.tolist()):
                blocked = {point}
                frontier = {point}
                for _ in range(max(0, int(adjacency_hops))):
                    nxt = set()
                    for vertex in frontier:
                        nxt.update(adjacency[vertex])
                    nxt -= blocked
                    if not nxt:
                        break
                    blocked |= nxt
                    frontier = nxt
                blocked_vertex = np.zeros(int(body.template.shape[0]), dtype=bool)
                blocked_vertex[list(blocked)] = True
                allowed_np[row] = ~blocked_vertex[torso_np].any(axis=1)
            self.allowed[side] = torch.as_tensor(allowed_np)
        self._first = (0, 0, 1)
        self._second = (1, 2, 2)

    def __call__(self, predicted, reference, state):
        """predicted/reference: full sampled body vertices [B,10475,3]; state [B,2]."""
        zero = predicted.sum() * 0.0
        total_active = total_valid = 0
        violations_all = []
        side_losses = {}
        side_valid_counts = {}
        for side_index, side in enumerate(SIDES):
            active = state[:, side_index] != 2
            if not bool(active.any()):
                side_losses[side] = zero
                side_valid_counts[side] = 0
                continue
            ids = self.points[side]
            p_count = len(ids)
            ref_points = reference[active][:, ids, :]
            pred_points = predicted[active][:, ids, :]
            ref_flat = reference[active][:, self.torso_faces.reshape(-1), :]
            pred_flat = predicted[active][:, self.torso_faces.reshape(-1), :]
            tri_count = len(self.torso_faces)
            nb = len(ref_points)
            total_active += nb * p_count
            ref_tri = ref_flat.view(nb, tri_count, 3, 3)
            pred_tri = pred_flat.view(nb, tri_count, 3, 3)
            allowed = self.allowed[side][None, :, :].expand(nb, -1, -1)
            with torch.no_grad():
                centers = ref_tri.mean(dim=2)  # [nb,S,3]
                center_distance = (ref_points[:, :, None, :] - centers[:, None, :, :]).square().sum(-1)
                mask = allowed.reshape(nb, p_count, tri_count) & (center_distance.isfinite())
                masked = center_distance.masked_fill(~mask, torch.inf)
                k = min(self.candidate_faces, tri_count)
                nearest_centers = masked.topk(k, dim=-1, largest=False).indices  # [nb,P,K]
                gathered_index = nearest_centers.reshape(nb, p_count * k)[:, :, None, None].expand(
                    -1, -1, 3, 3)
                tri_ref_candidates = ref_tri.gather(1, gathered_index).reshape(nb, p_count, k, 3, 3)
                bary_candidates, valid_candidates, dist2_candidates = _closest_barycentric(
                    ref_points[:, :, None, :], tri_ref_candidates)
                allowed_candidates = allowed.gather(2, nearest_centers)
                masked_dist = dist2_candidates.masked_fill(
                    ~(valid_candidates & allowed_candidates), torch.inf)
                best_k = masked_dist.argmin(dim=-1)  # [nb,P]
                min_dist = masked_dist.gather(-1, best_k[..., None]).squeeze(-1)
                selected_allowed = min_dist.isfinite()
                bary_sel = bary_candidates.gather(
                    2, best_k[:, :, None, None].expand(-1, -1, 1, 3)).squeeze(2)
                nearest = nearest_centers.gather(2, best_k[:, :, None]).squeeze(-1)
                tri_ref = ref_tri.gather(1, nearest[..., None, None].expand(-1, -1, 3, 3))
                tri_pred = pred_tri.gather(1, nearest[..., None, None].expand(-1, -1, 3, 3))
                basis_ref = _pair_frames(tri_ref)
                y_ref = (bary_sel[..., :, None] * tri_ref).sum(dim=2)
                offset_ref = ref_points - y_ref
                norm_ref = offset_ref.norm(dim=-1)
                n_ref = offset_ref / norm_ref.clamp_min(1e-8)[..., None]
                valid_ref = selected_allowed & (norm_ref > 1e-4) & torch.isfinite(n_ref).all(-1)
                d_ref = (offset_ref * n_ref).sum(-1)
                margin = torch.minimum(torch.full_like(d_ref, self.clearance_m), 0.5 * d_ref)
            y_pred = (bary_sel[..., :, None] * tri_pred).sum(dim=2)
            basis_pred = _pair_frames(tri_pred)
            rotation = basis_pred @ basis_ref.transpose(-1, -2)
            n_pred = (rotation @ n_ref[..., None]).squeeze(-1)
            d_pred = ((pred_points - y_pred) * n_pred).sum(-1)
            violation = (margin - d_pred).relu() / self.scale_m
            squared = violation.square()
            valid = valid_ref & torch.isfinite(d_pred) & torch.isfinite(squared)
            total_valid += int(valid.sum().item())
            if bool(valid.any()):
                violations_all.append(squared[valid].detach())
            per_sample = []
            for sample in range(nb):
                vals = squared[sample][valid[sample]]
                if vals.numel() == 0:
                    continue
                kk = min(self.topk, int(vals.numel()))
                top = torch.topk(vals, kk).values
                per_sample.append(0.5 * top.mean() + 0.5 * vals.mean())
            side_losses[side] = torch.stack(per_sample).mean() if per_sample else zero
            side_valid_counts[side] = int(valid.sum().item())
        loss = 0.5 * (side_losses.get("left", zero) + side_losses.get("right", zero))
        flat = torch.cat(violations_all) if violations_all else torch.zeros(0)
        details = {
            "arm_torso": loss,
            "arm_active_points": total_active,
            "arm_valid_points": total_valid,
            "arm_mean_violation_sq": flat.mean() if flat.numel() else torch.tensor(0.0),
            "arm_max_violation_sq": flat.max() if flat.numel() else torch.tensor(0.0),
            "arm_left_valid_points": side_valid_counts.get("left", 0),
            "arm_right_valid_points": side_valid_counts.get("right", 0),
            "arm_left_loss": side_losses.get("left", zero),
            "arm_right_loss": side_losses.get("right", zero),
        }
        return loss, details
