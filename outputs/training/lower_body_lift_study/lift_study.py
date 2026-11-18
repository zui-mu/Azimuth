"""Matched calibrated three-view ablation for seated foot lifts."""

import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.collision import _body_regions, assess_mesh
from azimuth.training.arm_pose_fusion import infer_landmarks
from azimuth.training.geometry_labels import _box_occlusion
from azimuth.training.geometry_pose_net import project_joints, triangulate_joints
from azimuth.training.phase45_study import decode, load_locator, load_pose_weights
from azimuth.training.pose_train import EVAL_JOINTS
from azimuth.training.upper_body_net import UpperBodyNet
from azimuth.training.upper_body_study import loss_components


STATES = ('ground', 'left', 'right')
SIDES = STATES[1:]
JOINTS = (4, 5, 7, 8, 10, 11)
POINTS = 10
IMAGE_SIZE = (192, 144)
HEIGHT_SCALE = .05
SEED = 20261116
HISTORY = Path('outputs/training')
LOCATOR = HISTORY / 'upper_body_landmark_study/results/weights.pt'
BASE = HISTORY / 'pose_mesh_contact_study/results/stage4/selected.pt'
BODY = Path('model/smplx/SMPLX_NEUTRAL.npz')
CHAIR = Path('model/chair.json')
CONTACT = HISTORY / 'contact_preservation_study/results/hip_clearance/weights.pt'
BLIND = HISTORY / 'blind_seated_assessment'


def camera_vector(record):
    k = np.asarray(record['K'])
    w, h = record['width'], record['height']
    return torch.tensor(np.r_[np.asarray(record['R']).flatten(), record['t'],
                               k[0, 0] / w, k[1, 1] / h, k[0, 2] / w, k[1, 2] / h],
                        dtype=torch.float32)


def calibrated_crop(record, bounds):
    left, top, right, bottom = bounds
    k = np.asarray(record['K'], dtype=float).copy()
    k[0, 2] -= left
    k[1, 2] -= top
    return camera_vector(dict(record, K=k, width=right-left, height=bottom-top))


def crop_for_camera(record):
    # Fixed metric work volume of legs in front of this known chair.
    volume = torch.tensor(list(product((-.32, .32), (-.06, .73), (-.46, .08))))
    xy, depth = project_joints(volume[None], camera_vector(record)[None, None])
    w, h = record['width'], record['height']
    if (depth <= .05).any():
        return (0, 0, w, h)
    px = xy[0, 0] * torch.tensor([w, h])
    a = (px.amin(0) - 4).floor().to(torch.int32)
    b = (px.amax(0) + 4).ceil().to(torch.int32)
    bounds = (max(0, int(a[0])), max(0, int(a[1])), min(w, int(b[0])), min(h, int(b[1])))
    if bounds[2]-bounds[0] < 24 or bounds[3]-bounds[1] < 24:
        return (0, 0, w, h)
    return bounds


def image_tensor(image):
    resized = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(resized).transpose(2, 0, 1).copy())


def observations(folder, records):
    full, lower, cameras, crop_cameras = [], [], [], []
    for record in records:
        distortion = np.asarray(record.get('distortion', 0))
        if np.any(distortion != 0):
            raise ValueError('This experiment expects undistorted RGB inputs')
        with Image.open(folder / record['image']) as file:
            img = file.convert('RGB')
        if img.size != (record['width'], record['height']):
            raise ValueError('Image size and calibration must match')
        bounds = crop_for_camera(record)
        full.append(image_tensor(img))
        lower.append(image_tensor(img.crop(bounds)))
        cameras.append(camera_vector(record))
        crop_cameras.append(calibrated_crop(record, bounds))
    return tuple(torch.stack(group) for group in (full, lower, cameras, crop_cameras))


def normalize(images):
    return images.float().div_(127.5).sub_(1.)


def examples(dataset):
    rows = json.loads((dataset / 'examples.json').read_text(encoding='utf-8'))['examples']
    ids = {row['id'] for row in rows}
    if len(ids) != len(rows):
        raise ValueError('Duplicate pose ID')
    for family in {row['family'] for row in rows}:
        members = [row for row in rows if row['family'] == family]
        if len(members) != 3 or {row['state'] for row in members} != set(STATES):
            raise ValueError(f'Expected one of each state for {family}')
        if len({row['split'] for row in members}) != 1:
            raise ValueError(f'Family crosses data partitions: {family}')
    if {row['split'] for row in rows} != {'train', 'val', 'test'}:
        raise ValueError('Expected nonempty train, validation and test families')
    return rows


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def seal(dataset):
    paths = ['examples.json']
    for row in examples(dataset):
        case = Path('cases') / row['id']
        views = case / 'views'
        cameras = json.loads((dataset / views / 'cameras.json').read_text(encoding='utf-8'))
        if len({c['id'] for c in cameras}) != len(cameras) or sum(c['split'] == 'holdout' for c in cameras) != 3:
            raise ValueError(f'Invalid camera partition for {case}')
        paths.extend(views / c['image'] for c in cameras)
        paths.extend((views / 'cameras.json', case / 'reference/pose.npz', case / 'reference/mesh.npz'))
    return {Path(path).as_posix(): digest(dataset / path) for path in paths}


class Capture:
    def __init__(self, dataset, pose_split, view_split, body, chair):
        self.rows = [row for row in examples(dataset) if row['split'] == pose_split]
        columns, q, t, points, heights = [], [], [], [], []
        foot_regions = _body_regions(body.template)
        soles = [foot_regions[side][region] for side in SIDES for region in ('heel', 'forefoot')]
        for row in self.rows:
            case = dataset / 'cases' / row['id']
            views = case / 'views'
            records = json.loads((views / 'cameras.json').read_text(encoding='utf-8'))
            records = sorted((c for c in records if c['split'] == view_split), key=lambda c: c['id'])
            names = tuple(c['id'] for c in records)
            if columns and names != self.names:
                raise ValueError('All matched cases must use the same shared camera identifiers')
            self.names = names
            columns.append(observations(views, records))
            pose, translation = load_pose(case / 'reference/pose.npz')
            with np.load(case / 'reference/mesh.npz') as mesh:
                foot = [mesh['vertices'][ids] for ids in soles]
                # Use a small local centroid at each sole station rather than a single vertex.
                stations = [v[np.argsort(v[:, 2])[:6]].mean(0) for v in foot]
                points.append(np.concatenate((mesh['joints_m'][list(JOINTS)], stations)))
                distances = [float(v[:, 2].min() - chair['floor_z']) for v in foot]
                heights.append([min(distances[:2]), min(distances[2:])])
            q.append(pose)
            t.append(translation)
        self.full, self.lower, self.cameras, self.crop_cameras = [torch.stack(col) for col in zip(*columns)]
        self.q, self.t = (torch.tensor(np.asarray(items), dtype=torch.float32) for items in (q, t))
        self.points = torch.tensor(np.asarray(points), dtype=torch.float32)
        self.heights = torch.tensor(heights, dtype=torch.float32)
        self.labels = torch.tensor([STATES.index(row['state']) for row in self.rows])
        self.pixels, depth = project_joints(self.points, self.crop_cameras)
        self.framed = (depth > .01) & ((self.pixels >= 0) & (self.pixels < 1)).all(-1)
        rotation = self.crop_cameras[..., :9].unflatten(-1, (3, 3))
        origin = -torch.einsum('bvji,bvj->bvi', rotation, self.crop_cameras[..., 9:12])[:, :, None]
        boxes = [(box['min'], box['max']) for box in chair['collision_boxes']]
        self.visible = self.framed & ~_box_occlusion(origin, self.points[:, None] - origin, boxes)


def lower_locator(upper=None):
    model = UpperBodyNet()
    if upper is not None:
        model.load_state_dict(upper.state_dict())
    model.visibility = nn.Linear(64, POINTS)
    model.location[-1] = nn.Conv2d(32, POINTS, 1)
    return model


def locator_loss(model, capture, ids):
    images = normalize(capture.lower.flatten(0, 1)[ids])
    return sum(a * b for a, b in zip((1., .20), loss_components(
        *model(images), capture.pixels.flatten(0, 1)[ids],
        capture.visible.flatten(0, 1)[ids], capture.framed.flatten(0, 1)[ids])))


def fit_locator(upper, train, val, steps):
    torch.manual_seed(SEED)
    model = lower_locator(upper)
    optim = torch.optim.AdamW(model.parameters(), lr=.001)
    train_count = train.lower.shape[0] * train.lower.shape[1]
    val_ids = torch.arange(val.lower.shape[0] * val.lower.shape[1])
    generator = torch.Generator().manual_seed(SEED)
    best_loss, best, history = float('inf'), None, []
    for step in range(1, steps + 1):
        model.train()
        ids = torch.randint(train_count, (12,), generator=generator)
        loss = locator_loss(model, train, ids)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step % 75 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                test = torch.stack([locator_loss(model, val, ids) for ids in val_ids.split(12)]).mean().item()
            history.append({'step': step, 'train': loss.item(), 'validation': test})
            print('locator', history[-1], flush=True)
            if test < best_loss:
                best_loss = test
                best = {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best)
    return model.eval(), history


class LiftHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(6 * 8 + POINTS * 4, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.state = nn.Linear(32, 3)
        self.height = nn.Linear(32, 2)

    def forward(self, upper, lower):
        feature = self.features(torch.cat((upper, lower), dim=-1))
        return self.state(feature), self.height(feature)


@torch.no_grad()
def all_landmarks(locator, images):
    points, confidence = [], []
    for group in images.flatten(0, 1).split(24):
        xy, weight = infer_landmarks(locator, normalize(group)[:, None])
        points.append(xy[:, 0])
        confidence.append(weight[:, 0])
    return tuple(torch.cat(results).unflatten(0, images.shape[:2]) for results in (points, confidence))


def lower_geometry(xy, confidence, cameras, prior):
    usable = (confidence >= .20) & ((xy >= 0) & (xy < 1)).all(-1)
    weights = confidence.square() * usable
    first, valid = triangulate_joints(xy, cameras, weights)
    projected, _ = project_joints(first, cameras)
    discrepancy = (projected - xy).norm(dim=-1)
    adjusted = weights * (.025 / discrepancy.clamp_min(.025))
    points, robust_valid = triangulate_joints(xy, cameras, adjusted)
    good = valid & robust_valid
    delta = torch.where(good[..., None], (points - prior) / .10, 0.).clamp(-3., 3.)
    reprojection, _ = project_joints(points, cameras)
    supports = usable & ((reprojection - xy).norm(dim=-1) < .022)
    ankle_xyz = points[:, 2:4]
    ankle_valid = good[:, 2:4] & (supports[:, :, 2:4].sum(1) >= 2)
    return torch.cat((delta, good[..., None]), -1).flatten(1), ankle_xyz, ankle_valid


@torch.no_grad()
def features(capture, upper, lower, base, prior, *, pair_swaps=False):
    up_xy, up_weight = all_landmarks(upper, capture.full)
    low_xy, low_weight = all_landmarks(lower, capture.lower)
    combos = torch.tensor(list(combinations(range(len(capture.names)), 3)))
    n, m = len(capture.rows), len(combos)
    pose_ids = torch.arange(n).repeat_interleave(m)
    view_ids = combos.repeat(n, 1)
    if pair_swaps:
        keys = {(r['family'], r['state']): i for i, r in enumerate(capture.rows)}
        swap = {'ground': 'left', 'left': 'right', 'right': 'left'}
        donor_ids = torch.tensor([keys[r['family'], swap[r['state']]] for r in capture.rows]).repeat_interleave(m)
    else:
        donor_ids = pose_ids
    p = pose_ids[:, None]
    d = donor_ids[:, None]
    xy, weight, cameras = up_xy[p, view_ids], up_weight[p, view_ids], capture.cameras[p, view_ids]
    arm = base.evidence(xy, weight, cameras)['features'].flatten(1)
    leg, ankle_xyz, ankle_valid = lower_geometry(low_xy[d, view_ids], low_weight[d, view_ids], capture.crop_cameras[p, view_ids], prior)
    return arm, leg, xy, weight, cameras, ankle_xyz, ankle_valid, pose_ids, view_ids, donor_ids


def scored(logits, heights, labels, truth):
    predicted = logits.argmax(1)
    estimate = heights.clamp(0, 2) * HEIGHT_SCALE
    elevated = labels > 0
    row = torch.arange(len(labels))[elevated]
    side = labels[elevated] - 1
    error = (estimate - truth).abs() * 1000
    return {'count': len(labels), 'state_correct': int((predicted == labels).sum()),
            'state_accuracy': (predicted == labels).float().mean().item(),
            'height_mae_mm': error.mean().item(),
            'raised_height_mae_mm': error[row, side].mean().item() if len(row) else None,
            'missed_raised_feet_at_5mm': int((estimate[row, side] <= .005).sum()),
            'raised_feet': len(row),
            'confusion_true_by_predicted': torch.bincount(labels * 3 + predicted, minlength=9).reshape(3, 3).tolist()}


def fit_head(arm, leg, labels, heights, val_arm, val_leg, val_labels, val_heights, steps):
    torch.manual_seed(SEED)
    model = LiftHead()
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    generator = torch.Generator().manual_seed(SEED + 1)
    best_score, best, chosen = float('inf'), None, None
    for step in range(1, steps + 1):
        indices = torch.randint(len(arm), (48,), generator=generator)
        logits, estimate = model(arm[indices], leg[indices])
        loss = F.cross_entropy(logits, labels[indices]) + 4 * F.smooth_l1_loss(estimate, heights[indices] / HEIGHT_SCALE)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                logits, estimate = model(val_arm, val_leg)
                score = scored(logits, estimate, val_labels, val_heights)
            objective = score['raised_height_mae_mm'] + (1. - score['state_accuracy']) * 25.
            if objective < best_score:
                best_score = objective
                best = {name: value.clone() for name, value in model.state_dict().items()}
                chosen = dict(score, step=step)
    return best, chosen


def setup(project):
    body = BodyModel(project / BODY)
    chair = json.loads((project / CHAIR).read_text(encoding='utf-8'))
    upper = load_locator(project / LOCATOR, 'cpu')
    base, checkpoint = load_pose_weights(project / BASE, 'cpu')
    return body, chair, upper, base, checkpoint['stats']


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def fit(args):
    if (args.output / 'weights.pt').exists():
        raise FileExistsError('Use a fresh output folder to keep selected weights reproducible')
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_seal = seal(args.dataset)
    write_json(args.output / 'dataset_sha256.json', dataset_seal)
    body, chair, upper, base, _ = setup(args.project)
    train = Capture(args.dataset, 'train', 'train', body, chair)
    val = Capture(args.dataset, 'val', 'train', body, chair)
    prior = train.points[train.labels == 0].mean(0)
    lower, history = fit_locator(upper, train, val, args.locator_steps)
    arm, leg, *_, ids, _, _ = features(train, upper, lower, base, prior)
    val_arm, val_leg, *_, val_ids, _, _ = features(val, upper, lower, base, prior)
    runs = {}
    for name, use_lower in (('arm_only', False), ('arm_and_leg', True)):
        weights, selection = fit_head(arm, leg if use_lower else torch.zeros_like(leg), train.labels[ids], train.heights[ids],
                                      val_arm, val_leg if use_lower else torch.zeros_like(val_leg),
                                      val.labels[val_ids], val.heights[val_ids], args.head_steps)
        runs[name] = {'weights': weights, 'selection': selection}
        print(name, selection, flush=True)
    identities = {asset.as_posix(): digest(args.project / asset) for asset in (LOCATOR, BASE, BODY, CHAIR)}
    torch.save({'lower_locator': lower.state_dict(), 'heads': runs, 'prior': prior, 'identity': identities,
                'data_sha256': digest(args.output / 'dataset_sha256.json')}, args.output / 'weights.pt')
    write_json(args.output / 'training.json', {'seed': SEED, 'locator_history': history,
                                              'head_steps': args.head_steps, 'locator_steps': args.locator_steps,
                                              'train_triples': len(ids), 'val_triples': len(val_ids),
                                              'validation': {k: v['selection'] for k, v in runs.items()}})


def read_models(args):
    saved = torch.load(args.output / 'weights.pt', weights_only=True, map_location='cpu')
    if any(digest(args.project / path) != sha for path, sha in saved['identity'].items()):
        raise ValueError('Selected model expects the original geometry and checkpoints')
    lower = lower_locator().eval()
    lower.load_state_dict(saved['lower_locator'])
    heads = {}
    for label, data in saved['heads'].items():
        head = LiftHead().eval()
        head.load_state_dict(data['weights'])
        heads[label] = head
    return saved, lower, heads


def previous_contact(project, body, chair, base, stats):
    from azimuth.training.contact_optimization import CorrectedPose
    from azimuth.training.hip_contact_corrector import HipContactCorrector
    from azimuth.training.mesh_training import MeshTraining

    mesh = MeshTraining(body, chair)
    correction = HipContactCorrector(mesh).eval()
    correction.load_state_dict(torch.load(project / CONTACT, weights_only=True, map_location='cpu')['model_state'])
    return CorrectedPose(base, stats, mesh, correction).eval()


def export(folder, body, q, t):
    folder.mkdir(parents=True, exist_ok=True)
    q, t = torch.as_tensor(q), torch.as_tensor(t)
    vertices, joints = body(q, t)
    save_pose(folder / 'pose.npz', q.numpy(), t.numpy())
    np.savez_compressed(folder / 'mesh.npz', vertices=vertices.numpy(), faces=body.faces, joints_m=joints.numpy())


def summarize_mesh(body, chair, q, t, ref_q, ref_t):
    vertices, joints = body(torch.as_tensor(q), torch.as_tensor(t))
    gold_vertices, gold_joints = body(ref_q, ref_t)
    mesh = assess_mesh(vertices.numpy(), body.faces, chair, body.template)
    joint_error = (joints - gold_joints).norm(dim=-1) * 1000
    return {'height_mm': [min(mesh['feet_gap_mm'][side].values()) for side in SIDES],
            'chair_intersection': bool(sum(mesh['intersecting_triangles_by_component'].values())
                                       or mesh['components_enclosed_by_human_mesh']),
            'ground_mm': mesh['ground_penetration_mm'],
            'nearest_seat_gap_mm': min(v for v in mesh['seat_gap_mm'].values() if v is not None),
            'lower_joint_mm': joint_error[list(JOINTS)].mean().item(),
            'full_joint_mm': joint_error[EVAL_JOINTS].mean().item(),
            'vertex_mm': (vertices - gold_vertices).norm(dim=-1).mean().item() * 1000}


def into_mesh(refiner, q, t, logits, heights, ankle_xyz=None, ankle_valid=None):
    state = logits.argmax().item()
    estimate = heights.clamp(0, 2).numpy() * HEIGHT_SCALE
    target = np.zeros(2)
    if state:
        target[state - 1] = estimate[state - 1]
    anchors = {}
    if state and target[state - 1] > .005 and ankle_valid is not None and ankle_valid[state - 1]:
        anchors[SIDES[state - 1]] = ankle_xyz[state - 1].numpy()
    return refiner.refine(q.numpy(), t.numpy(), left_height_m=float(target[0]), right_height_m=float(target[1]),
                          ankle_targets_m=anchors)


def mesh_totals(rows, key):
    def mean(field):
        return sum(r[key][field] for r in rows) / len(rows)

    raised = [(r, STATES.index(r['state']) - 1) for r in rows if r['state'] != 'ground']
    ground = [r for r in rows if r['state'] == 'ground']
    detected = [(r[key]['height_mm'][side] > 5 and r[key]['height_mm'][1-side] <= 5) for r, side in raised]
    return {'cases': len(rows), 'raised_cases': len(raised), 'correct_only_raised_side': sum(detected),
            'ground_cases': len(ground), 'false_lift_ground_cases': sum(max(r[key]['height_mm']) > 5 for r in ground),
            'missed_raised_feet_at_5mm': sum(r[key]['height_mm'][side] <= 5 for r, side in raised),
            'raised_height_mae_mm': sum(abs(r[key]['height_mm'][side] - r['truth_height_mm'][side])
                                        for r, side in raised) / len(raised) if raised else None,
            'chair_intersection_cases': sum(r[key]['chair_intersection'] for r in rows),
            'ground_penetration_cases_at_01mm': sum(r[key]['ground_mm'] > .1 for r in rows),
            'seat_gap_over_5mm_cases': sum(r[key]['nearest_seat_gap_mm'] > 5 for r in rows),
            'lower_joint_mm': mean('lower_joint_mm'), 'full_joint_mm': mean('full_joint_mm'), 'vertex_mm': mean('vertex_mm')}


def checked_case(folder):
    records = json.loads((folder / 'cameras.json').read_text(encoding='utf-8'))
    if len(records) != 3 or len({r['id'] for r in records}) != 3:
        raise ValueError('Expected exactly three distinct calibrated views')
    return observations(folder, records)


@torch.no_grad()
def measure_inputs(case, upper, lower, base, prior):
    full, cropped, cameras, crop_cameras = (x[None] for x in checked_case(case))
    xy, weight = infer_landmarks(upper, normalize(full))
    low_xy, low_weight = infer_landmarks(lower, normalize(cropped))
    arm = base.evidence(xy, weight, cameras)['features'].flatten(1)
    leg, ankle_xyz, ankle_valid = lower_geometry(low_xy, low_weight, crop_cameras, prior)
    return arm, leg, xy, weight, cameras, ankle_xyz, ankle_valid


@torch.no_grad()
def assess(args):
    from lift_mesh import LiftMeshRefiner

    saved, lower, heads = read_models(args)
    seal_path = args.output / 'dataset_sha256.json'
    if digest(seal_path) != saved['data_sha256'] or seal(args.dataset) != json.loads(seal_path.read_text(encoding='utf-8')):
        raise ValueError('Dataset changed since the training run')
    body, chair, upper, base, stats = setup(args.project)
    refiner = LiftMeshRefiner(args.project, body=body, chair=chair)
    old_model = previous_contact(args.project, body, chair, base, stats)
    prior = saved['prior']
    report = {'dataset': {}, 'sealed_previous': {}, 'weights_sha256': digest(args.output / 'weights.pt')}
    for view_group in ('train', 'holdout'):
        test = Capture(args.dataset, 'test', view_group, body, chair)
        arm, leg, xy, weight, cameras, xyz, reliable, ids, _, _ = features(test, upper, lower, base, prior)
        metrics = {}
        for name, head in heads.items():
            confidence, height = head(arm, leg if name == 'arm_and_leg' else torch.zeros_like(leg))
            metrics[name] = scored(confidence, height, test.labels[ids], test.heights[ids])
        swap_arm, swap_leg, *_, donor = features(test, upper, lower, base, prior, pair_swaps=True)
        swap_conf, swap_height = heads['arm_and_leg'](swap_arm, swap_leg)
        metrics['swap_lower_target_original'] = scored(swap_conf, swap_height, test.labels[ids], test.heights[ids])
        metrics['swap_lower_target_donor'] = scored(swap_conf, swap_height, test.labels[donor], test.heights[donor])
        report['dataset'][view_group] = {'cameras': list(test.names), 'metrics': metrics, 'pose_count': len(test.rows)}
        print(view_group, metrics, flush=True)
        if view_group != 'holdout':
            continue
        old_q, old_t = decode(old_model(xy, weight, cameras), stats)
        raw_q, raw_t = decode(base(xy, weight, cameras), stats)
        conf, est = heads['arm_and_leg'](arm, leg)
        rows = []
        for i, reference in enumerate(test.rows):
            q, t, check = into_mesh(refiner, raw_q[i], raw_t[i], conf[i], est[i], xyz[i], reliable[i])
            hq, ht, _ = into_mesh(refiner, raw_q[i], raw_t[i], conf[i], est[i])
            refs = (test.q[i], test.t[i])
            row = {'id': reference['id'], 'state': reference['state'], 'truth_height_mm': (test.heights[i] * 1000).tolist(),
                   'predicted_state': STATES[conf[i].argmax().item()], 'mesh_target_mm': check['requested_height_mm'],
                   'ankle_target_status': check['ankle_target_status'],
                   'old_contact': summarize_mesh(body, chair, old_q[i], old_t[i], *refs),
                   'raw_stage4': summarize_mesh(body, chair, raw_q[i], raw_t[i], *refs),
                   'height_only': summarize_mesh(body, chair, hq, ht, *refs),
                   'lower_contact': summarize_mesh(body, chair, q, t, *refs)}
            rows.append(row)
            export(args.output / 'reconstructions' / row['id'] / 'old_contact', body, old_q[i], old_t[i])
            export(args.output / 'reconstructions' / row['id'] / 'lower_contact', body, q, t)
        report['dataset'][view_group]['mesh'] = {
            'examples': rows, **{method: mesh_totals(rows, method) for method in ('raw_stage4', 'old_contact', 'height_only', 'lower_contact')}}
        print('heldout meshes', {method: mesh_totals(rows, method) for method in ('old_contact', 'lower_contact')}, flush=True)
    write_json(args.output / 'evaluation.json', report)
    blind_path = args.project / BLIND
    blind = json.loads((blind_path / 'sealed_manifest.json').read_text(encoding='utf-8'))
    hashes = {path: fingerprint for case in blind['poses'] for path, fingerprint in case['input_hashes'].items()}
    if any(digest(blind_path / path) != fingerprint for path, fingerprint in hashes.items()):
        raise ValueError('The previous independent test inputs do not match their seal')
    report['previously_sealed_files_verified'] = len(hashes)
    old_weights = dict(locator=LOCATOR, baseline=BASE, corrector=CONTACT, body=BODY, chair=CHAIR,
                       chair_blend=Path('model/chair.blend'))
    if any(digest(args.project / path) != blind['model_sha256'][key] for key, path in old_weights.items()):
        raise ValueError('The historical comparison assets do not match their seal')
    for view_group in ('full', 'crop'):
        rows = []
        for item in blind['poses']:
            case = blind_path / 'cases' / item['id']
            arm, leg, xy, weight, cameras, xyz, reliable = measure_inputs(case / view_group, upper, lower, base, prior)
            raw_q, raw_t = decode(base(xy, weight, cameras), stats)
            old_q, old_t = decode(old_model(xy, weight, cameras), stats)
            conf, est = heads['arm_and_leg'](arm, leg)
            q, t, check = into_mesh(refiner, raw_q[0], raw_t[0], conf[0], est[0], xyz[0], reliable[0])
            ref_q, ref_t = (torch.as_tensor(x) for x in load_pose(case / 'reference/pose.npz'))
            actual = summarize_mesh(body, chair, ref_q, ref_t, ref_q, ref_t)['height_mm']
            rows.append({'id': item['id'], 'state': SIDES[int(np.argmax(actual))] if max(actual) > 5 else 'ground',
                         'truth_height_mm': actual, 'predicted_state': STATES[conf[0].argmax().item()],
                         'mesh_target_mm': check['requested_height_mm'],
                         'ankle_target_status': check['ankle_target_status'],
                         'old_contact': summarize_mesh(body, chair, old_q[0], old_t[0], ref_q, ref_t),
                         'lower_contact': summarize_mesh(body, chair, q, t, ref_q, ref_t)})
        report['sealed_previous'][view_group] = {
            'examples': rows, **{method: mesh_totals(rows, method) for method in ('old_contact', 'lower_contact')}}
        print('previous blind', view_group, {method: mesh_totals(rows, method) for method in ('old_contact', 'lower_contact')}, flush=True)
    write_json(args.output / 'evaluation.json', report)


@torch.no_grad()
def render_shift(args):
    saved, lower, heads = read_models(args)
    base_capture = json.loads((args.dataset / 'capture_plan.json').read_text(encoding='utf-8'))
    alt_capture = json.loads((args.alternate / 'capture_plan.json').read_text(encoding='utf-8'))
    if (base_capture['camera_records'] != alt_capture['camera_records']
            or base_capture['chair_sha256'] != alt_capture['chair_sha256']
            or base_capture['render_engine'] == alt_capture['render_engine']
            or any(base_capture['reference_mesh_sha256'][k] != v
                   for k, v in alt_capture['reference_mesh_sha256'].items())):
        raise ValueError('Render comparison must preserve scene geometry and calibration')
    _, _, upper, base, _ = setup(args.project)
    rows = [r for r in examples(args.dataset) if r['split'] == 'test']
    if {r['id'] for r in rows} != alt_capture['reference_mesh_sha256'].keys():
        raise ValueError('Alternate capture must contain the held-out poses')
    labels = torch.tensor([STATES.index(r['state']) for r in rows])
    heights = torch.tensor([[r['height_mm'][side] * .001 for side in SIDES] for r in rows])
    runs = {}
    for dataset, config in ((args.dataset, base_capture), (args.alternate, alt_capture)):
        arms, legs = [], []
        for row in rows:
            path = dataset / 'cases' / row['id'] / 'views'
            records = json.loads((path / 'cameras.json').read_text(encoding='utf-8'))
            if records != config['camera_records']:
                raise ValueError('The image calibration differs from the paired render plan')
            records = sorted((c for c in records if c['split'] == 'holdout'), key=lambda c: c['id'])
            full, cropped, cameras, crop_cameras = (x[None] for x in observations(path, records))
            xy, weight = infer_landmarks(upper, normalize(full))
            low_xy, low_weight = infer_landmarks(lower, normalize(cropped))
            arms.append(base.evidence(xy, weight, cameras)['features'].flatten(1))
            legs.append(lower_geometry(low_xy, low_weight, crop_cameras, saved['prior'])[0])
        logits, estimate = heads['arm_and_leg'](torch.cat(arms), torch.cat(legs))
        runs[config['render_engine']] = {
            'metrics': scored(logits, estimate, labels, heights),
            'predicted': {row['id']: STATES[int(state)] for row, state in zip(rows, logits.argmax(1))}}
    write_json(args.output / 'render_shift.json', runs)
    print('matched renderer comparison', runs, flush=True)


@torch.no_grad()
def predict(args):
    from lift_mesh import LiftMeshRefiner

    if args.destination.exists():
        raise FileExistsError(args.destination)
    body, chair, upper, base, stats = setup(args.project)
    saved, lower, heads = read_models(args)
    arm, leg, xy, weight, cameras, xyz, reliable = measure_inputs(args.case, upper, lower, base, saved['prior'])
    conf, estimate = heads['arm_and_leg'](arm, leg)
    q, t = decode(base(xy, weight, cameras), stats)
    refiner = LiftMeshRefiner(args.project, body=body, chair=chair)
    predicted_q, predicted_t, checks = into_mesh(refiner, q[0], t[0], conf[0], estimate[0], xyz[0], reliable[0])
    export(args.destination, body, predicted_q, predicted_t)
    write_json(args.destination / 'checks.json', {'classified_state': STATES[conf[0].argmax().item()], **checks})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'assess', 'predict', 'render_shift'))
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--alternate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', type=Path)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--locator-steps', type=int, default=900)
    parser.add_argument('--head-steps', type=int, default=450)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    globals()[args.phase](args)


if __name__ == '__main__':
    main()
