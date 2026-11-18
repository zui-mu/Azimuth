"""Paired scene-appearance and motion comparisons for calibrated Azimuth pose fits."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch


STUDY = Path(__file__).resolve().parent
RESOLUTION = STUDY.with_name('lower_body_resolution_study')
INITIAL = STUDY.with_name('lower_body_multiview_consistency_study') / 'results/image/weights.pt'
sys.path.insert(0, str(RESOLUTION))
import resolution_study as shared
from resolution_study import app, lift, FloorHead, LOWER_SIZE, STYLES
from azimuth.body import load_pose
from azimuth.collision import _body_regions
from azimuth.training.geometry_pose_net import triangulate_joints
from azimuth.training.pose_train import reconstruct_joints


MODES = ('single', 'varied')
ROLE = {'train':'train', 'val':'val', 'test':'holdout'}
VIEW_COUNT = {'train': 5, 'val': 5, 'test': 3}
FAMILY_COUNT = {'train': 8, 'val': 4, 'test': 8}
APPEARANCE = dict(standard='plain', varied='varied')
WRISTS = (20, 21)
ARM = (16, 17, 18, 19, 20, 21)


def rows_for(reference, split):
    rows = [r for r in app.read(reference / 'examples.json')['examples'] if r['split'] == split]
    families = {r['family'] for r in rows}
    count = FAMILY_COUNT[split]
    if len(rows) != 4 * count or len(families) != count or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Expected {count} matched {split} families')
    for family in families:
        group = {r['action']: r['state'] for r in rows if r['family'] == family}
        if group != {'ground':'ground', 'left':'left', 'right':'right', 'reach':'ground'}:
            raise ValueError(f'Invalid paired actions in {family}')
    return sorted(rows, key=lambda r: r['id'])


def calibration(records):
    keys = ('id', 'K', 'R', 't', 'width', 'height', 'distortion', 'split')
    return [tuple(r.get(k) for k in keys) for r in records]


def capture(args, body, chair, split):
    ref_root = args.study / 'references'
    rows = rows_for(ref_root, split)
    frame, local = {k: [] for k in STYLES}, {k: [] for k in STYLES}
    cameras, crops, sizes, pose, pos, points, files, ref_joints = [], [], [], [], [], [], [], []
    regions = _body_regions(body.template)
    rig = None
    for row in rows:
        for style in STYLES:
            folder = args.study / 'captures' / APPEARANCE[style] / 'cases' / row['id'] / 'views'
            records = sorted(app.read(folder / 'cameras.json'), key=lambda c: c['id'])
            if len(records) != VIEW_COUNT[split] or any(c['split'] != ROLE[split] for c in records):
                raise ValueError(f'Unexpected camera partition in {folder}')
            if rig is None:
                rig = calibration(records)
            elif rig != calibration(records):
                raise ValueError(f'Unpaired appearance observations in {folder}')
            images, lower, k, crop_k, dims = [], [], [], [], []
            for rec in records:
                rgb = shared.image(folder, rec)
                cut = lift.crop_for_camera(rec)
                patch = rgb.crop(cut).resize(LOWER_SIZE, Image.Resampling.LANCZOS)
                images.append(lift.image_tensor(rgb))
                lower.append(torch.from_numpy(np.array(patch).transpose(2, 0, 1).copy()))
                k.append(lift.camera_vector(rec))
                crop_k.append(lift.calibrated_crop(rec, cut))
                dims.append((cut[2]-cut[0], cut[3]-cut[1]))
                files.append(folder / rec['image'])
            files.append(folder / 'cameras.json')
            if style == 'standard':
                cameras.append(torch.stack(k))
                crops.append(torch.stack(crop_k))
                sizes.append(dims)
            frame[style].append(torch.stack(images))
            local[style].append(torch.stack(lower))
        ref = ref_root / 'cases' / row['id'] / 'reference'
        q, t = load_pose(ref / 'pose.npz')
        pose.append(q)
        pos.append(t)
        points.append(app.points_from_mesh(ref / 'mesh.npz', regions))
        with np.load(ref / 'mesh.npz') as mesh:
            ref_joints.append(mesh['joints_m'].astype(np.float32))
        files.extend((ref / 'pose.npz', ref / 'mesh.npz'))
    cameras, crops = torch.stack(cameras), torch.stack(crops)
    points = torch.tensor(np.asarray(points), dtype=torch.float32)
    pixel, depth = lift.project_joints(points, crops)
    framed = (depth > .01) & ((pixel >= 0.) & (pixel < 1.)).all(-1)
    r = crops[..., :9].unflatten(-1, (3, 3))
    origin = -torch.einsum('bvji,bvj->bvi', r, crops[..., 9:12])[:, :, None]
    bounds = [(box['min'], box['max']) for box in chair['collision_boxes']]
    visible = framed & ~lift._box_occlusion(origin, points[:, None] - origin, bounds)
    return SimpleNamespace(rows=rows, full={s: torch.stack(frame[s]) for s in STYLES},
                           lower={s: torch.stack(local[s]) for s in STYLES}, cameras=cameras, crop_cameras=crops,
                           points=points, pixels=pixel, visible=visible, framed=framed, sizes=torch.tensor(sizes), files=files,
                           heights=torch.tensor([[p['height_mm'][s] / 1000. for s in lift.SIDES] for p in rows]),
                           labels=torch.tensor([lift.STATES.index(row['state']) for row in rows]),
                           q=torch.tensor(np.asarray(pose)), t=torch.tensor(np.asarray(pos)), ref_joints=torch.tensor(np.asarray(ref_joints)))


def development(args, body, chair):
    train, val = (capture(args, body, chair, role) for role in ('train', 'val'))
    a, b = (group.cameras[0, :, :12] for group in (train, val))
    if torch.isclose(a[:, None], b[None, :], atol=1e-5, rtol=0.).all(-1).any():
        raise ValueError('Validation must use independent camera poses')
    return train, val


def initialize(chair):
    details = app.read(INITIAL.with_name('training.json'))
    if lift.digest(INITIAL) != details['weights_sha256']:
        raise ValueError('Known model initialization changed')
    state = torch.load(INITIAL, map_location='cpu', weights_only=True)
    if state['floor_z'] != chair['floor_z']:
        raise ValueError('Model and fixed chair floor plane disagree')
    lower, head = lift.lower_locator(), FloorHead(chair['floor_z'])
    lower.load_state_dict(state['locator'])
    head.load_state_dict(state['head'])
    return lower, head


def fit_lower(args):
    body, chair, _, _, _ = lift.setup(args.project)
    train, val = development(args, body, chair)
    out = args.output / 'lower' / args.mode
    out.mkdir(parents=True, exist_ok=False)
    seal = shared.signature(args.project, [*train.files, *val.files])
    lift.write_json(out / 'development_sha256.json', seal)
    lower, _ = initialize(chair)
    if args.mode == 'single':
        train.lower['varied'] = train.lower['standard']
    lower, log = shared.fit_locator(lower, train, val, args.locator_steps, args.mode)
    weights = out / 'weights.pt'
    torch.save(lower.state_dict(), weights)
    lift.write_json(out / 'training.json', dict(mode=args.mode, locator_steps=args.locator_steps, locator=log,
                   weights_sha256=lift.digest(weights), development_sha256=lift.digest(out / 'development_sha256.json'),
                   initialization=lift.digest(INITIAL)))


def weights_with_hash(folder):
    file = folder / 'weights.pt'
    info = app.read(folder / 'training.json')
    if lift.digest(file) != info['weights_sha256']:
        raise ValueError(f'Frozen appearance weights changed: {folder}')
    return torch.load(file, map_location='cpu', weights_only=True)


def locators(args, mode):
    upper_path, lower_path = [args.output / part / mode for part in ('upper', 'lower')]
    upper, lower = lift.UpperBodyNet().eval(), lift.lower_locator().eval()
    upper.load_state_dict(weights_with_hash(upper_path)['model_state'])
    lower.load_state_dict(weights_with_hash(lower_path))
    return upper, lower


def fit_head(args):
    from resolution_gate import calibrate_gate

    body, chair, _, base, _ = lift.setup(args.project)
    train, val = development(args, body, chair)
    expected = app.read(args.output / 'lower' / args.mode / 'development_sha256.json')
    if shared.signature(args.project, [*train.files, *val.files]) != expected:
        raise ValueError('The paired development data changed after lower-body training')
    upper, lower = locators(args, args.mode)
    _, head = initialize(chair)
    prior = train.points[train.labels == 0].mean(0)
    if args.mode == 'single':
        train.full['varied'], train.lower['varied'] = train.full['standard'], train.lower['standard']
    tr, valid = (shared.feature_batches(group, upper, lower, base, prior) for group in (train, val))
    head, selection = shared.fit_head(head, tr, valid, prior, args.head_steps)
    with torch.no_grad():
        evidence = [shared.evidence(head, valid[s], prior, chair['floor_z'])[2] for s in STYLES]
        merged = {k: torch.cat([item[k] for item in evidence]) for k in evidence[0]}
        gate, validation = calibrate_gate(merged, torch.cat([valid[s].labels for s in STYLES]))
    out = args.output / 'head' / args.mode
    out.mkdir(parents=True, exist_ok=False)
    file = out / 'weights.pt'
    torch.save(dict(state=head.state_dict(), prior=prior, floor_z=chair['floor_z']), file)
    lift.write_json(out / 'training.json', dict(mode=args.mode, steps=args.head_steps, weights_sha256=lift.digest(file),
                   selection=selection, gate=gate, gate_validation=validation,
                   references_sha256=lift.digest(args.study / 'references/examples.json'),
                   locator_sha256={k: lift.digest(args.output/k/args.mode/'weights.pt') for k in ('upper','lower')}))
    print(args.mode, 'head', selection, 'gate', validation, flush=True)


def pair_index(rows):
    lookup = {(r['family'], r['action']): i for i, r in enumerate(rows)}
    families = sorted({r['family'] for r in rows})
    return [(lookup[f, 'ground'], lookup[f, 'left'], lookup[f, 'right'], lookup[f, 'reach']) for f in families]


def paired_motion(data, wrists, state, ready):
    rows = []
    for ground, left, right, reach in pair_index(data.rows):
        truth = data.ref_joints[reach, WRISTS, :] - data.ref_joints[ground, WRISTS, :]
        predicted = wrists[reach] - wrists[ground]
        large_side = truth.norm(dim=-1).argmax().item()
        t, p = truth[large_side], predicted[large_side]
        magnitude = t.norm().item()
        ratio = float(p @ t) / max(magnitude**2, 1e-8)
        error = (p-t).norm().item() * 1000.
        rows.append({'family': data.rows[ground]['family'], 'reach_target_mm': magnitude * 1000., 'reach_projected_ratio': ratio,
                     'reach_displacement_error_mm': error, 'reach_recovered': ratio >= .5 and error <= 80.,
                     'paired_foot_action_correct': int(state[left] == 1) + int(state[right] == 2),
                     'paired_foot_action_confirmed': int(ready[left] and state[left] == 1) + int(ready[right] and state[right] == 2),
                     'ground_and_reach_both_ground': bool(state[ground] == 0 and state[reach] == 0),
                     'reach_wrist_delta_mm': [float(x)*1000. for x in p], 'reference_wrist_delta_mm': [float(x)*1000. for x in t]})
    return {'reach_recovered': sum(r['reach_recovered'] for r in rows), 'reach_pairs': len(rows),
            'reach_displacement_mae_mm': sum(r['reach_displacement_error_mm'] for r in rows) / len(rows),
            'correct_foot_action_pairs': sum(r['paired_foot_action_correct'] for r in rows),
            'confirmed_foot_action_pairs': sum(r['paired_foot_action_confirmed'] for r in rows),
            'ground_and_reach_both_ground': sum(r['ground_and_reach_both_ground'] for r in rows),
            'pairs': rows}


def camera_ids(args, split):
    example = rows_for(args.study/'references', split)[0]['id']
    path = args.study / 'captures/plain/cases' / example / 'views/cameras.json'
    return torch.stack([lift.camera_vector(c)[:12] for c in app.read(path)])


@torch.no_grad()
def assess(args):
    from itertools import combinations
    from resolution_gate import apply_gate, summarize_gate

    body, chair, _, base, stats = lift.setup(args.project)
    for train, test in combinations((camera_ids(args, k) for k in ROLE), 2):
        if torch.isclose(train[:, None], test[None, :], atol=1e-5, rtol=0.).all(-1).any():
            raise ValueError('Camera pose reused across roles')
    data = capture(args, body, chair, 'test')
    labels = args.study / 'references/examples.json'
    lift.write_json(args.output / 'assessment_sha256.json', shared.signature(args.project, [*data.files, labels]))
    result = {}
    for mode in MODES:
        upper, lower = locators(args, mode)
        directory = args.output / 'head' / mode
        saved = weights_with_hash(directory)
        info = app.read(directory / 'training.json')
        if any(lift.digest(args.output/name/mode/'weights.pt') != stamp for name, stamp in info['locator_sha256'].items()):
            raise ValueError('Appearance model paired with different locator')
        if lift.digest(labels) != info['references_sha256']:
            raise ValueError('Label manifest changed after checkpoint selection')
        prior = saved['prior']
        head = FloorHead(saved['floor_z']).eval()
        head.load_state_dict(saved['state'])
        parts = shared.feature_batches(data, upper, lower, base, prior)
        inferred, groups = {}, {}
        for style, pair in parts.items():
            logits, height, rays = shared.evidence(head, pair, prior, chair['floor_z'])
            ready = apply_gate(rays, info['gate'])
            q, t = lift.decode(base(pair.upper_xy, pair.upper_conf, data.cameras), stats)
            joints = reconstruct_joints(body, q, t)
            wrists = joints[:, WRISTS]
            states = logits.argmax(1)
            height_mm = height.clamp(0, 2) * lift.HEIGHT_SCALE * 1000.
            inferred[style] = SimpleNamespace(wrist=wrists, height=height_mm, state=states)
            summary = lift.scored(logits, height, data.labels, data.heights)
            summary['arm_joint_mae_mm'] = float((joints[:, ARM] - data.ref_joints[:, ARM]).norm(dim=-1).mean() * 1000.)
            summary['wrist_mae_mm'] = float((wrists - data.ref_joints[:, WRISTS]).norm(dim=-1).mean() * 1000.)
            motion = paired_motion(data, wrists, states, ready)
            scored = SimpleNamespace(logits=logits, height=height, ankle=pair.ankles, ankle_valid=pair.valid, use=ready)
            print(mode, style, 'pose', summary, flush=True)
            mesh = app.mesh_scores(args, style, data, scored, pair.upper_xy, pair.upper_conf, body, chair, base, stats)
            groups[style] = dict(pose=summary, motion=motion, gate=summarize_gate(rays, data.labels, ready), mesh=mesh)
            print(mode, style, 'mesh', {k:v for k,v in mesh.items() if k!='examples'}, flush=True)
        a, b = [inferred[s] for s in STYLES]
        result[mode] = {'styles':groups, 'same_action_different_appearance':{
            'poses':len(data.rows), 'same_foot_class_count':int((a.state == b.state).sum()),
            'wrist_drift_mm':float((a.wrist - b.wrist).norm(dim=-1).mean() * 1000.),
            'foot_height_drift_mm':float((a.height - b.height).abs().mean())}}
        lift.write_json(args.output / 'evaluation.json', result)


@torch.no_grad()
def diagnose(args):
    """Separate appearance errors in 2D from the fixed upper pose regressor."""
    sealed = app.read(args.output / 'assessment_sha256.json')
    if any(lift.digest(args.project / path) != expected for path, expected in sealed.items()):
        raise ValueError('Truth-point diagnostic requires unchanged assessment inputs')
    body, chair, _, base, stats = lift.setup(args.project)
    data = capture(args, body, chair, 'test')
    target, depth = lift.project_joints(data.ref_joints[:, ARM], data.cameras)
    reliable = (depth > .01) & ((target >= 0.) & (target < 1.)).all(-1)
    q, t = lift.decode(base(target, reliable.float(), data.cameras), stats)
    joints = reconstruct_joints(body, q, t)
    oracle = paired_motion(data, joints[:, WRISTS], data.labels, torch.ones_like(data.labels, dtype=torch.bool))
    metrics = {'truth_2d': {'arm_joint_mae_mm': float((joints[:, ARM] - data.ref_joints[:, ARM]).norm(dim=-1).mean()*1000),
                           'reach_recovered': oracle['reach_recovered'], 'reach_pairs': oracle['reach_pairs'],
                           'reach_displacement_mae_mm': oracle['reach_displacement_mae_mm']}}
    for mode in MODES:
        upper, _ = locators(args, mode)
        metrics[mode] = {}
        for style in STYLES:
            points, confidence = lift.all_landmarks(upper, data.full[style])
            offsets = ((points-target) * points.new_tensor((256., 192.))).norm(dim=-1)
            weights = torch.where(confidence > .20, confidence.square(), 0.)
            tri, valid = triangulate_joints(points[:, :, -2:], data.cameras, weights[:, :, -2:])
            displacement = paired_motion(data, tri, data.labels, torch.ones_like(data.labels, dtype=torch.bool))
            covered, recovered = 0, 0
            for (ground, _, _, reach), row in zip(pair_index(data.rows), displacement['pairs'], strict=True):
                change = data.ref_joints[reach, WRISTS, :] - data.ref_joints[ground, WRISTS, :]
                side = change.norm(dim=-1).argmax().item()
                if bool(valid[ground, side] & valid[reach, side]):
                    covered += 1
                    recovered += row['reach_recovered']
            metrics[mode][style] = {'keypoint_error_px': offsets[reliable].mean().item(),
                                    'triangulated_reach_coverage': covered, 'triangulated_reach_recovered': recovered,
                                    'reach_pairs': displacement['reach_pairs']}
    lift.write_json(args.output / 'upper_diagnostic.json', metrics)
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit-lower','fit-head','assess','diagnose'))
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, default=STUDY / 'results')
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--locator-steps', type=int, default=600)
    parser.add_argument('--head-steps', type=int, default=350)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.project, args.study, args.output = (p.resolve() for p in (args.project, args.study, args.output))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.phase.startswith('fit') and (not args.mode or min(args.locator_steps,args.head_steps) < 1):
        parser.error('Fitting requires a mode and positive step counts')
    {'fit-lower':fit_lower, 'fit-head':fit_head, 'assess':assess, 'diagnose':diagnose}[args.phase](args)


if __name__ == '__main__':
    main()
