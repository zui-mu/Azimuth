"""Place predicted sole heights on an existing Azimuth SMPL-X estimate."""

from pathlib import Path

import numpy as np
import torch

from azimuth.body import BodyModel, JOINT_COUNT, JOINT_INDEX
from azimuth.case import read_json
from azimuth.collision import assess_mesh
from azimuth.training.mesh_training import MeshTraining


SIDES = ('left', 'right')
SOLE_NAMES = tuple(f'{side}_{part}' for side in SIDES for part in ('heel', 'forefoot'))
ANKLES = tuple(JOINT_INDEX[f'{side}_ankle'] for side in SIDES)
ACTIVE = tuple(JOINT_INDEX[f'{side}_{part}'] for part in ('hip', 'knee', 'ankle', 'foot') for side in SIDES)
ANGLE_LIMITS_DEG = np.repeat([22., 35., 38., 15.], 2)
ANGLE_COSTS = np.repeat([.18, .13, .1, .23], 2)
PLANTED_CLEARANCE_M = .00075
MAX_ANKLE_DISPLACEMENT_M = .16


def collision_free(geometry):
    return (geometry['ground_penetration_mm'] <= .1 and geometry['maximum_sampled_penetration_mm'] <= .1
            and not geometry['components_enclosed_by_human_mesh']
            and not any(geometry['intersecting_triangles_by_component'].values()))


class LiftMeshRefiner:
    """Bound local leg pitch changes while preserving the root, torso and arms."""

    def __init__(self, project, *, body=None, chair=None):
        model_dir = Path(project) / 'model'
        self.body = body if body is not None else BodyModel(model_dir / 'smplx' / 'SMPLX_NEUTRAL.npz')
        self.chair = chair if chair is not None else read_json(model_dir / 'chair.json')
        self.mesh = MeshTraining(self.body, self.chair)

    def _residuals(self, q, t, angle_changes, targets_mm, ankle_targets, ankle_weights, seat_weights):
        n = len(angle_changes)
        variants = q.expand(n, -1, -1).clone()
        variants[:, ACTIVE, 0] += q.new_tensor(np.deg2rad(angle_changes))
        vertices, joints = torch.vmap(self.mesh.surface)(variants, t.expand(n, -1))
        soles = torch.stack([vertices[:, getattr(self.mesh, name), 2].amin(dim=1) for name in SOLE_NAMES], dim=1)
        sole_heights_mm = 1000 * (soles - self.mesh.floor_z)

        # Feet cannot go through the floor even when both predicted heights are positive.
        floor_depth_mm = (.15 - sole_heights_mm).relu()
        low, high = self.mesh.chair_boxes.unbind(dim=1)
        points = vertices[:, :, None, :]
        box_depth = torch.minimum(points - low, high - points).amin(dim=-1).amax(dim=1)
        box_depth_mm = 1000 * (box_depth + .0001).relu()

        # The lift should leave the seated body supported. Measure distance to
        # the finite seat surface, so a nearby vertex outside it cannot count.
        seat_distances = []
        for side in SIDES:
            seat_vertices = vertices[:, getattr(self.mesh, f'{side}_seat')]
            xy = seat_vertices[..., :2]
            miss = (self.mesh.seat_low - xy).relu() + (xy - self.mesh.seat_high).relu()
            elevation = seat_vertices[..., 2:3] - self.mesh.seat_z - PLANTED_CLEARANCE_M
            distance = torch.linalg.vector_norm(torch.cat((miss, elevation), dim=-1), dim=-1)
            seat_distances.append(1000 * distance.amin(dim=1))
        seat_drift_mm = torch.stack(seat_distances, dim=1) * seat_weights

        # Keep the original ankle placement in the absence of image evidence.
        # Give reliable triangulated depth enough weight to fix the bend direction.
        ankle_error_mm = 1000 * (joints[:, ANKLES] - ankle_targets) * ankle_weights
        return torch.cat((sole_heights_mm - targets_mm, 8 * floor_depth_mm, 8 * box_depth_mm, seat_drift_mm,
                          ankle_error_mm.flatten(1), q.new_tensor(angle_changes * ANGLE_COSTS)), dim=1).numpy()

    @torch.no_grad()
    def refine(self, q, t, *, left_height_m, right_height_m, ankle_targets_m=None):
        """Return pose, translation, and full-mesh checks for metric sole-height requests.

        The low point of both the heel and forefoot is placed near the height
        request because this pilot uses flat-soled lifts. A ground request uses
        a small positive clearance. The collision checks describe the returned
        candidate even when conflicting geometry prevents satisfying a target.
        Optionally provide a calibrated XYZ ankle point for each raised side.
        """
        q = np.asarray(q, dtype=np.float32)
        t = np.asarray(t, dtype=np.float32)
        heights = np.array([left_height_m, right_height_m], dtype=np.float64)
        if q.shape != (JOINT_COUNT, 3) or t.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(t).all():
            raise ValueError('Expected a finite native SMPL-X pose and translation')
        if not np.isfinite(heights).all() or np.any(heights < 0.):
            raise ValueError('Expected finite nonnegative foot heights in metres')
        ankle_targets_m = ankle_targets_m or {}
        if any(side not in SIDES for side in ankle_targets_m):
            raise ValueError('Ankle targets must use left or right side names')

        source_q, source_t = torch.from_numpy(q), torch.from_numpy(t)
        _, source_joints = self.body(source_q, source_t, mesh=False)
        ankle_targets = source_joints[list(ANKLES)].clone()
        ankle_weights = source_q.new_tensor([[.045, .045, 0.]] * len(SIDES))
        seat_weights = source_q.new_ones(len(SIDES))
        status = dict.fromkeys(SIDES, 'missing')
        for index, side in enumerate(SIDES):
            if side not in ankle_targets_m:
                continue
            target = source_q.new_tensor(np.asarray(ankle_targets_m[side]))
            if target.shape != (3,) or not torch.isfinite(target).all():
                status[side] = 'nonfinite_or_invalid_shape'
            elif heights[index] <= .005:
                status[side] = 'planted'
            elif torch.linalg.vector_norm(target - ankle_targets[index]) > MAX_ANKLE_DISPLACEMENT_M:
                status[side] = 'outlier'
            else:
                status[side] = 'used'
                ankle_targets[index] = target
                ankle_weights[index] = source_q.new_tensor([.13, .65, .18])
                # A raised thigh may leave the seat while the support side stays planted.
                seat_weights[index] = .18
        targets_mm = source_q.new_tensor(1000 * np.repeat(np.maximum(heights, PLANTED_CLEARANCE_M), 2))

        def residuals(angle_changes):
            return self._residuals(source_q, source_t, angle_changes, targets_mm, ankle_targets, ankle_weights,
                                   seat_weights)

        initial = np.zeros((3, len(ACTIVE)))
        # Near-vertical shins have little first-order vertical ankle motion.
        # Try both bending directions with a compensating ankle pitch.
        knee_seed = np.minimum(28., np.rad2deg(np.sqrt(2. * heights / .38)))
        initial[1, 2:4], initial[1, 4:6] = -knee_seed, knee_seed
        initial[2] = -initial[1]
        initial_cost = np.linalg.norm(residuals(initial), axis=1)
        changes = initial[initial_cost.argmin()]
        epsilon_deg = .06
        damping = .1 * np.eye(len(ACTIVE))
        differences = epsilon_deg * np.eye(len(ACTIVE))
        for _ in range(22):
            # The min over a sole is piecewise smooth. Batched finite differences
            # and backtracking keep the solve stable as the lowest vertex changes.
            grid = np.vstack((changes, changes + differences, changes - differences))
            sampled = residuals(grid)
            current = sampled[0]
            ahead, behind = np.split(sampled[1:], 2)
            jacobian = (ahead - behind).T / (2. * epsilon_deg)
            update, *_ = np.linalg.lstsq(np.vstack((jacobian, damping)),
                                         np.r_[-current, np.zeros(len(ACTIVE))], rcond=None)
            update *= min(1., 6. / max(6., np.abs(update).max()))
            steps = update * np.array([1., .5, .25, .125, .0625, .03125])[:, None]
            candidates = np.clip(changes + steps, -ANGLE_LIMITS_DEG, ANGLE_LIMITS_DEG)
            proposed = residuals(candidates)
            scores = np.linalg.norm(proposed, axis=1)
            best = int(scores.argmin())
            if np.linalg.norm(current) - scores[best] < .001:
                break
            changes = candidates[best]

        pose = q.copy()
        pose[list(ACTIVE), 0] += np.deg2rad(changes)
        vertices, joints = self.body(torch.from_numpy(pose), source_t)
        geometry = assess_mesh(vertices.numpy(), self.body.faces, self.chair, self.body.template)
        clear = collision_free(geometry)
        if not clear and 'used' in status.values():
            unanchored_pose, _, unanchored = self.refine(q, t, left_height_m=left_height_m,
                                                        right_height_m=right_height_m)
            if unanchored['collision_free']:
                unanchored['ankle_target_status'] = {side: 'collision_fallback' if value == 'used' else value
                                                    for side, value in status.items()}
                return unanchored_pose, t.copy(), unanchored
        measured_mm = {side: min(geometry['feet_gap_mm'][side].values()) for side in SIDES}
        errors_mm = {side: measured_mm[side] - 1000 * height for side, height in zip(SIDES, heights)}
        ankle_errors_mm = 1000 * torch.linalg.vector_norm(joints[list(ANKLES)] - ankle_targets, dim=1)
        return pose, t.copy(), {
            'requested_height_mm': {side: 1000 * height for side, height in zip(SIDES, heights)},
            'measured_height_mm': measured_mm,
            'height_error_mm': errors_mm,
            'geometry': geometry,
            'collision_free': clear,
            'seat_supported': any(gap is not None and -.1 <= gap <= 5. for gap in geometry['seat_gap_mm'].values()),
            'max_native_pitch_change_deg': float(np.abs(changes).max()),
            'ankle_target_status': status,
            'ankle_fit_distance_mm': {side: float(error) if status[side] == 'used' else None
                                      for side, error in zip(SIDES, ankle_errors_mm)},
        }
