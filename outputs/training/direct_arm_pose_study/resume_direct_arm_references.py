"""Preserve completed gestures and solve one ground offset shared by each new family."""

import argparse
from pathlib import Path

import numpy as np
import torch

import build_direct_arm_references as original
from azimuth.case import read_json
from azimuth.expanded_poses import fit_arm


MAX_RAISE_MM = 3.


def shifted(builder, fitted, height_mm):
    _, _, pose, translation = fitted
    translation = translation.copy()
    # Native SMPL-X y is the calibrated chair vertical axis.
    translation[1] += height_mm / 1000.
    vertices, joints = builder.forward(pose, translation)
    return vertices, joints, pose, translation


def support(builder, fitted):
    vertices = fitted[0]
    lowest = float(1000. * (vertices[:, 2].min() - builder.chair['floor_z']))
    return max(0., .12 - lowest) if lowest < -.08 else 0.


def geometry(builder, fitted):
    return original.check_geometry(builder, fitted, fitted, 'ground', 0.)


def reach_with_support(builder, base, action, side, rng):
    _, j, pose, t = base
    _, _, wrist = original.ARMS[side]
    for _ in range(10):
        target_pose = pose.copy()
        controls = original.options_for(rng, action, side)
        fit = fit_arm(builder.model, target_pose, t, side, *controls)
        target_pose[wrist] = pose[wrist]
        if fit['fit_residual_mm'] > 3.:
            continue
        points, joints = builder.forward(target_pose, t)
        delta = joints[wrist] - j[wrist]
        magnitude = float(1000. * np.linalg.norm(delta))
        if magnitude < original.MIN_REACH_MM or not original.direction_check(action, side, delta, pose, target_pose):
            continue
        fitted = points, joints, target_pose, t
        proposed = support(builder, fitted)
        for height in (proposed, proposed + .4, proposed + .9):
            if height <= MAX_RAISE_MM and geometry(builder, shifted(builder, fitted, height))['passed']:
                metadata = {'reach_side': side, 'arm_target': fit, 'controls': controls}
                return fitted, metadata, height
    raise ValueError(f'No candidate for {side} {action} within the common support range')


def balanced_family(builder, rng, role, ordinal):
    for _ in range(12):
        controls = original.base_spec(rng)
        for extra, scale in ((0., 1.), (.030, 1.), (.061, .85), (.080, .65)):
            base, fitted_arms = original.build_ground(builder, controls, extra, scale)
            if geometry(builder, base)['passed'] and max(v['fit_residual_mm'] for v in fitted_arms.values()) <= 3.:
                break
        else:
            continue
        motions = {'base': (base, {'base_controls': controls, 'base_arm_fit': fitted_arms}, 0.)}
        try:
            for j, action in enumerate(original.ACTIONS[1:]):
                side = original.SIDES[(ordinal + j) % 2]
                motions[action] = reach_with_support(builder, base, action, side, rng)
        except ValueError as failure:
            print(role, ordinal, 'retry', failure, flush=True)
            continue
        required = max(height for _, _, height in motions.values())
        for height in (required, required + .25, required + .65):
            if height > MAX_RAISE_MM:
                continue
            ground_joints = shifted(builder, base, height)[1]
            supported = {}
            for action, (fitted, metadata, _) in motions.items():
                fitted = shifted(builder, fitted, height)
                report = geometry(builder, fitted)
                if not report['passed']:
                    break
                fields = {**report, **metadata, 'shared_vertical_shift_mm': height}
                if action != 'base':
                    wrist = original.ARMS[metadata['reach_side']][2]
                    delta = fitted[1][wrist] - ground_joints[wrist]
                    fields.update(wrist_delta_m=delta.tolist(), wrist_displacement_mm=float(1000.*np.linalg.norm(delta)))
                supported[action] = fitted, fields
            if len(supported) == len(original.ACTIONS):
                return supported
    raise RuntimeError(f'Unable to settle {role} family {ordinal} with a common translation')


def saved_row(output, group, action):
    ref = output / 'cases' / f'{group}_{action}' / 'reference'
    quality = read_json(ref / 'quality.json')
    names = ('id', 'family', 'split', 'action', 'state', 'height_mm')
    if action != 'base':
        names += ('reach_side', 'wrist_displacement_mm', 'wrist_delta_m')
    return {**{name: quality[name] for name in names},
            'reference_sha256': {name: original.sha256_file(ref / name)
                                 for name in ('pose.npz', 'mesh.npz', 'quality.json')}}


@torch.no_grad()
def resume(project, output):
    first = read_json(output / 'examples_pilot.json')
    sources = {**first['sources_sha256'], Path(__file__).name: original.sha256_file(Path(__file__))}
    builder = original.make_builder(project)
    examples = []
    for role, size in original.COUNTS.items():
        for n in range(size):
            group = f'arm_{role}_{n + 1:02d}'
            complete = [(output / 'cases' / f'{group}_{action}' / 'reference' / 'quality.json').is_file()
                        for action in original.ACTIONS]
            if any(complete):
                if not all(complete):
                    raise ValueError(f'Unexpected partially generated family: {group}')
                examples.extend(saved_row(output, group, action) for action in original.ACTIONS)
                print(group, 'preserved', flush=True)
            else:
                rng = np.random.default_rng(np.random.SeedSequence([original.SEEDS[role], n, 99443]))
                motion = balanced_family(builder, rng, role, n)
                for action, (fitted, report) in motion.items():
                    examples.append(original.write_case(output, role, group, action, fitted, report, builder.model.faces))
                print(group, 'settled mm', motion['base'][1]['shared_vertical_shift_mm'], flush=True)
        if role == 'train':
            if examples[:20] != first['examples']:
                raise ValueError('Rendered pilot references changed')
            original.write_manifest(output, 'examples_train.json', examples, sources)
        if role == 'val':
            original.write_manifest(output, 'examples_dev.json', examples, sources)
    original.write_manifest(output, 'examples.json', examples, sources)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=original.STUDY.parents[2])
    parser.add_argument('--output', type=Path, default=original.STUDY / 'references')
    args = parser.parse_args()
    torch.set_num_threads(3)
    resume(args.project.resolve(), args.output.resolve())
    original.audit(args.project.resolve(), args.output.resolve())
