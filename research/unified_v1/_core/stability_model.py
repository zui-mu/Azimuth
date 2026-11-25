"""Frozen inference subset of stability_model.py."""

from copy import deepcopy

import torch

from .c1_model import C1Pose, SEAT_TARGET_M, MAX_SEAT_STEP_M, floor_constrain, planted_height_shift, seat_gap

from .contact_model import _external_geometry

from .geometry_pilot import parameters

from .pose_net import pack_pose

def foot_features(seed, observations, evidence, supports, root_pose_z):
    local, weight = _external_geometry(evidence, 'foot', observations['contact']['foot_xyz_m'], vector=True)
    pelvis, pelvis_weight = _external_geometry(evidence, 'pelvis', root_pose_z, vector=False)
    weight = (weight / 0.65).clamp(max=1.0)
    stations = observations['contact']['foot_xyz_m'].lerp(local, weight[..., None])
    pelvis_z = root_pose_z.lerp(pelvis, pelvis_weight)
    floor, seat = (supports[:, 0], supports[:, 1])
    origin = stations.new_tensor([0.0, 0.0, 1.0]) * floor[:, None]
    cues = ((stations - origin[:, None]) * 4.0).clamp(-4.0, 4.0).flatten(1)
    features = torch.cat((seed.clamp(-8.0, 8.0), cues, weight, ((pelvis_z - seat) * 4.0).clamp(-4.0, 4.0)[:, None]), dim=-1)
    return (features, stations, pelvis_z, weight, pelvis_weight)

class StabilityPose(C1Pose):

    def __init__(self, body, state):
        super().__init__(body, state)
        self.variant = 'frozen'
        self.station_reader = deepcopy(self.base)
        self.requires_grad_(False)

    def forward(self, images, cameras, boxes, box_mask, supports, evidence=None, *, seat_feedback=True):
        evidence = {} if evidence is None else evidence
        args = (images, cameras, boxes, box_mask, supports)
        seed, observations = self.base(*args, evidence=evidence)
        stats = self.checkpoint_stats()
        q0, t0 = parameters(seed, stats)
        up = self.decoder.to_chair[2]
        root_z = (t0 + self.decoder.pelvis) @ up
        features, _, pelvis, foot_weight, pelvis_weight = foot_features(seed, observations, evidence, supports, root_z)
        t0 = t0 + (pelvis - root_z)[:, None] * up
        with torch.no_grad():
            self.station_reader.eval()
            station_seed, station_obs = self.station_reader(*args, evidence=evidence)
            _, station_t = parameters(station_seed, stats)
            station_z = (station_t + self.decoder.pelvis) @ up
            station_features, station_xyz, _, _, _ = foot_features(station_seed, station_obs, evidence, supports, station_z)
        floor = supports[:, 0]
        feet = station_xyz.reshape(-1, 2, 2, 3)
        residual = self.plantar(station_features).reshape(-1, 2, 5)
        highest = feet[..., 2].amax(dim=-1) - floor[:, None]
        logits = ((0.012 - highest) / 0.004).clamp(-12.0, 12.0) + 3.0 * residual[..., 4].tanh()
        planted = logits.sigmoid()
        tilt = 0.002 * residual[..., 3].tanh()
        xy = feet[..., :2] + (0.01 * residual[..., :2].tanh()).unsqueeze(-2)
        z = feet[..., 2] + ((0.002 + 0.008 * planted) * residual[..., 2].tanh()).unsqueeze(-1)
        z = z + torch.stack((-tilt, tilt), dim=-1)
        z = z + planted_height_shift(z, floor, planted).unsqueeze(-1)
        proposed = torch.cat((xy, z.unsqueeze(-1)), dim=-1).reshape_as(station_xyz)
        constrained = floor_constrain(proposed, floor, self.floor_mode)
        ankle_target, frame = self.transfer(constrained.reshape(-1, 2, 2, 3), floor)
        visible = (foot_weight.reshape(-1, 2, 2) > 0.0).any(dim=-1)
        first_q, first_reach = self._decode(q0, t0, ankle_target, frame, visible)
        gap, valid = seat_gap(self.regions.seat_vertices(first_q, t0), supports)
        confidence = self.seat_control(features)[:, 0].sigmoid()
        apply = valid & visible.all(dim=-1) & (pelvis_weight > 0.0) & (gap.abs() <= 0.08) & seat_feedback
        dz = (self.seat_gain * confidence * (SEAT_TARGET_M - gap)).clamp(-MAX_SEAT_STEP_M, MAX_SEAT_STEP_M)
        dz = torch.where(apply, dz, 0.0)
        final_t = t0 + dz[:, None] * up
        second_q, second_reach = self._decode(q0, final_t, ankle_target, frame, visible)
        final_q = torch.where(apply[:, None, None], second_q, first_q)
        raw = (pack_pose(final_q, final_t) - stats['target_mean']) / stats['target_scale']
        raw = torch.where((visible.any(dim=-1) | (pelvis_weight > 0.0))[:, None], raw, seed)
        final_surface = self.regions(final_q, final_t)
        final_gap, final_valid = seat_gap(final_surface.index_select(1, self.regions.seat), supports)
        observations['target'] = dict(q=final_q, trans=final_t, stations=constrained, proposed_stations=proposed, reachable=torch.where(apply[:, None], second_reach, first_reach), foot_used=visible)
        observations['plantar'] = dict(region_gap_m=self.regions.sole_minima(final_surface, floor), planted_logits=logits, planted_probability=planted, station_gap_m=constrained[..., 2] - floor[:, None])
        observations['seat_feedback'] = dict(applied=apply, gap_valid=valid, initial_gap_m=gap, final_gap_m=final_gap, final_gap_valid=final_valid, root_delta_m=dz, confidence=confidence)
        return (raw, observations)
