"""Build four new one-foot-raised SMPL-X references in the Azimuth chair frame."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.case import read_json, write_json
from azimuth.collision import assess_mesh
from azimuth.expanded_poses import clearance_screen, fit_arm, sanity
from azimuth.pilot_poses import ANKLES, PilotBuilder
from azimuth.training.pose_train import EVAL_JOINTS


@dataclass(frozen=True)
class RaisedSpec:
    side: str
    height_mm: float
    lean_deg: float
    twist_deg: float
    seat_shift_mm: float
    spread_deg: float
    left_ankle_forward_mm: float
    right_ankle_forward_mm: float
    left_arm_direction: tuple
    right_arm_direction: tuple
    left_elbow_deg: float
    right_elbow_deg: float


SPECS = (
    RaisedSpec('left', 18., 5., -6., 4., 1.2, 26., -15.,
               (-.16,.16,-.24), (.20,.06,-.27), 79., 42.),
    RaisedSpec('right', 29., 2., 8., 10., 1.9, 13., 41.,
               (-.22,.07,-.25), (.17,.14,-.19), 50., 97.),
    RaisedSpec('left', 42., 11., 3., 7., .8, 150., 22.,
               (-.18,.23,-.14), (.15,.11,-.26), 55., 73.),
    RaisedSpec('right', 55., 8., -9., 13., 2.5, -17., 53.,
               (-.17,.18,-.24), (.21,.21,-.19), 101., 59.),
)


def solve(builder, spec, initial_scale):
    pose, position = builder.pose.copy(), builder.translation.copy()
    pose[[3, 6, 9], 0] += np.deg2rad(np.array([.40, .35, .25]) * spec.lean_deg * initial_scale)
    pose[[3, 6, 9], 1] += np.deg2rad(np.array([.35, .35, .30]) * spec.twist_deg * initial_scale)
    pose[[1, 2], 2] += np.deg2rad([spec.spread_deg, -spec.spread_deg]) * initial_scale
    position[2] += spec.seat_shift_mm * initial_scale / 1000.

    # Pose-corrective blend shapes can slightly move the soles when arm angles
    # change. Fit the arms before solving the final surface contact targets.
    arms = {}
    for direction, flex, side, sign in ((spec.left_arm_direction, spec.left_elbow_deg, 'left', -1),
                                       (spec.right_arm_direction, spec.right_elbow_deg, 'right', 1)):
        arms[side] = fit_arm(builder.model, pose, position, side, direction, flex, (sign * .16, 1., .20))

    height = np.array([.9, .9, .9, .9, .9, .9])
    height[[1, 2] if spec.side == 'left' else [4, 5]] = spec.height_mm
    targets = np.r_[height, builder.ankle_depth + initial_scale *
                    np.array([spec.left_ankle_forward_mm, spec.right_ankle_forward_mm])]

    def residual(parameters):
        vertices, joints, _, _ = builder.candidate(pose, position, parameters)
        gaps = builder.support_gaps(vertices)
        if gaps is None:
            return np.full(8, 1000.)
        return np.r_[gaps, 1000 * joints[ANKLES, 1]] - targets

    parameters = np.zeros(8)
    if spec.left_ankle_forward_mm >= 100. and spec.side == 'left':
        # Begin with forward knee extension and a level sole. This provides
        # enough floor clearance without requiring much thigh elevation.
        parameters[3], parameters[5] = -26., 26.
    step_matrix = np.diag([.04] * 7 + [.08])
    for _ in range(44):
        err = residual(parameters)
        if np.abs(err).max() < .10:
            break
        jacobian = np.stack([(residual(parameters + step) - err) / h
                             for step, h in zip(step_matrix, step_matrix.diagonal())], axis=1)
        update, *_ = np.linalg.lstsq(np.vstack([jacobian, .05 * np.eye(8)]),
                                    np.r_[-err, np.zeros(8)], rcond=None)
        for scale in (1., .5, .25, .125):
            candidate = parameters + scale * np.clip(update, -6., 6.)
            if np.linalg.norm(residual(candidate)) < np.linalg.norm(err):
                parameters = candidate
                break
        else:
            break

    vertices, joints, pose, position = builder.candidate(pose, position, parameters)
    return pose, position, vertices, joints, arms


def inspect(builder, spec, pose, position, vertices, joints):
    body = builder.model
    geometry = assess_mesh(vertices, body.faces, builder.chair, body.template)
    arm_clearance = clearance_screen(body, vertices)
    anatomy = sanity(body, pose, position, vertices, joints, builder.pose)
    support = 'right' if spec.side == 'left' else 'left'
    gap = min(geometry['feet_gap_mm'][spec.side].values())

    def touching(mm):
        return mm is not None and -.1 <= mm <= 5.

    contact_labels = {'seat': {side: touching(mm) for side, mm in geometry['seat_gap_mm'].items()},
                      'feet': {side: {site: touching(mm) for site, mm in sites.items()}
                               for side, sites in geometry['feet_gap_mm'].items()}}
    checks = {
        'no_chair_penetration': not any(geometry['intersecting_triangles_by_component'].values())
            and not geometry['components_enclosed_by_human_mesh'] and geometry['maximum_sampled_penetration_mm'] <= .1,
        'no_floor_penetration_above_0_1_mm': geometry['ground_penetration_mm'] <= .1,
        'seat_support': any(contact_labels['seat'].values()),
        'other_foot_planted': all(contact_labels['feet'][support].values()),
        'raised_foot_height': 15. <= gap <= 60. and abs(gap - spec.height_mm) <= 3.,
        'anatomy': anatomy['passed'],
        'distal_arm_clearance_min_8_mm': arm_clearance['passed'],
    }
    return {'passed': all(checks.values()), 'checks': checks, 'geometry': geometry, 'anatomy': anatomy,
            'arm_clearance': arm_clearance, 'raised_side': spec.side, 'support_side': support,
            'min_raised_clearance_mm': gap, 'contact_labels': contact_labels}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def generate(project, output):
    torch.set_num_threads(4)
    model_root = project / 'model'
    weights = model_root / 'smplx' / 'SMPLX_NEUTRAL.npz'
    seated = model_root / 'seated_pose.npz'
    chair = model_root / 'chair.json'
    model = BodyModel(weights)
    builder = PilotBuilder(model, *load_pose(seated), read_json(chair))

    dataset = project / 'data/training/multiview_poses_v1/manifest.json'
    files = read_json(dataset)['pose_files']
    old_joints = []
    for name, paths in files.items():
        with np.load(project / paths['geometry'], allow_pickle=False) as entry:
            old_joints.append((name, entry['joints_m'][EVAL_JOINTS]))
    cases = []
    for counter, spec in enumerate(SPECS, 1):
        name = f'raised_{counter:02d}'
        for scale in (1., .8, .6, .4):
            pose, position, vertices, joints, arms = solve(builder, spec, scale)
            report = inspect(builder, spec, pose, position, vertices, joints)
            # A shallow seat/floor overlap can be cleared by bounded vertical
            # translation, provided the recorded foot and seat contacts survive.
            depth = max(report['geometry']['maximum_sampled_penetration_mm'],
                        report['geometry']['ground_penetration_mm'])
            clearance_shift = 0.
            if not report['passed'] and 0. < depth <= 2.5:
                clearance_shift = depth + .6
                position[1] += clearance_shift / 1000.
                vertices, joints = builder.forward(pose, position)
                report = inspect(builder, spec, pose, position, vertices, joints)
            if report['passed']:
                break
        else:
            raise RuntimeError(f'{name} failed geometric validation: {report}')
        nearest, distance = min(((old_id, np.linalg.norm(joints[EVAL_JOINTS] - old, axis=1).mean() * 1000)
                                 for old_id, old in old_joints), key=lambda row: row[1])
        if distance <= 1e-3:
            raise ValueError(f'{name} duplicates the existing pose {nearest}')
        directory = output / name
        directory.mkdir(parents=True, exist_ok=False)
        save_pose(directory / 'pose.npz', pose, position)
        np.savez_compressed(directory / 'mesh.npz', vertices=vertices, faces=model.faces, joints_m=joints,
                            pose_native=pose, translation_native_m=position)
        report.update(pose_id=name, category='raised', controls=asdict(spec), applied_control_scale=scale,
                      extra_upward_clearance_shift_mm=clearance_shift,
                      arms=arms, nearest_existing_pose=nearest, nearest_existing_joint_mpjpe_mm=float(distance),
                      sources={'body_sha256':sha(weights), 'origin_pose_sha256':sha(seated), 'chair_sha256':sha(chair)})
        write_json(directory / 'quality.json', report)
        cases.append(report)
        print(name, spec.side, 'lift', round(report['min_raised_clearance_mm'], 3), 'mm, nearest',
              nearest, round(distance, 2), 'mm, scale', scale, flush=True)
    write_json(output / 'manifest.json', {'method':'new controls on neutral seated base, support and clearance solved',
                                         'cases':cases})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.project, args.output)
