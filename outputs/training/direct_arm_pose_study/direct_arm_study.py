"""Direct shoulder and elbow rotations from three calibrated Azimuth images."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


STUDY = Path(__file__).resolve().parent
SCENE = STUDY.with_name('lower_body_scene_appearance_study')
sys.path.insert(0, str(SCENE))
from scene_pose_study import app, lift, shared
from azimuth.body import axis_angle_to_matrix, load_pose
from azimuth.collision import assess_mesh
from azimuth.training.geometry_pose_net import project_joints, triangulate_joints
from azimuth.training.pose_train import reconstruct_joints
from azimuth.training.upper_body_net import decode_pixels


ARMS = (16, 17, 18, 19, 20, 21)
TORSO = (0, 3, 6, 9, 13, 14)
STYLE = ('plain', 'varied')
ACTIONS = ('base', 'forward', 'side', 'high', 'bend')
SEED = 20261122
UPPER_ROOT = SCENE / 'results/upper/varied'


def apply_rotations(initial, angles):
    return torch.cat((initial[..., :16, :], angles, initial[..., 20:, :]), dim=-2)


class ArmPoseNet(nn.Module):
    """Merge joint-neighborhood observations from each camera into four rotations."""

    token_features = 57
    context_features = 48

    def __init__(self, mean):
        super().__init__()
        self.register_buffer('mean', mean.detach().float())
        self.view = nn.Sequential(nn.Linear(self.token_features, 48), nn.LayerNorm(48), nn.SiLU(),
                                  nn.Linear(48, 48), nn.SiLU())
        self.weight = nn.Linear(48, 1)
        self.pose = nn.Sequential(nn.Linear(6 * 48 + self.context_features, 160), nn.LayerNorm(160), nn.SiLU(),
                                  nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 12))
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)

    def forward(self, views, context):
        features = self.view(views)
        confidence = views[..., -1:].clamp_min(.10)
        weight = (self.weight(features) + confidence.log()).softmax(dim=1)
        merged = (features * weight).sum(dim=1).flatten(1)
        estimate = self.pose(torch.cat((merged, context), dim=1)).reshape(-1, 4, 3)
        return self.mean + estimate


def select_rows(reference, manifest, split, count):
    path = reference / manifest
    rows = [r for r in app.read(path)['examples'] if r['split'] == split]
    ids = {r['id'] for r in rows}
    groups = {r['family'] for r in rows}
    if len(ids) != len(rows) or len(rows) != count * len(ACTIONS) or len(groups) != count:
        raise ValueError(f'Unexpected {split} pose families in {path}')
    for group in groups:
        actions = [r['action'] for r in rows if r['family'] == group]
        if sorted(actions) != sorted(ACTIONS):
            raise ValueError(f'Inconsistent paired actions in {group}')
    return sorted(rows, key=lambda row: row['id'])


def frames(folder, records):
    photos = []
    for entry in records:
        if np.any(np.asarray(entry.get('distortion', 0)) != 0):
            raise ValueError('Expected rectified RGB images')
        with Image.open(folder / entry['image']) as picture:
            if picture.size != (entry['width'], entry['height']):
                raise ValueError(f'Calibration dimensions differ from the image in {folder}')
            photos.append(lift.image_tensor(picture.convert('RGB')))
    return torch.stack(photos)


def capture(args, rows, role):
    images, cameras, poses, translations, joints, files = [], [], [], [], [], []
    view_count = 6 if role == 'train' else 3
    shared_camera = None
    reference = args.study / 'references'
    for row in rows:
        appearances = []
        for style in STYLE:
            target = args.study / 'captures' / style / 'cases' / row['id'] / 'views'
            records = sorted(app.read(target / 'cameras.json'), key=lambda item: item['id'])
            if len(records) != view_count or any(record['split'] != role for record in records):
                raise ValueError(f'Unexpected camera role or count in {target}')
            camera = torch.stack([lift.camera_vector(record) for record in records])
            if shared_camera is None:
                shared_camera = camera
            elif not torch.equal(camera, shared_camera):
                raise ValueError('Calibration differs across matched appearances or poses')
            appearances.append(frames(target, records))
            files.extend((target / 'cameras.json', *(target / r['image'] for r in records)))
        images.append(torch.stack(appearances))
        cameras.append(shared_camera)
        stem = reference / 'cases' / row['id'] / 'reference'
        q, t = load_pose(stem / 'pose.npz')
        poses.append(q)
        translations.append(t)
        with np.load(stem / 'mesh.npz') as mesh:
            joints.append(mesh['joints_m'][list(ARMS)].astype(np.float32))
        files.extend((stem / 'pose.npz', stem / 'mesh.npz'))
    pairs = {(r['family'], r['action']): i for i, r in enumerate(rows)}
    return SimpleNamespace(rows=rows, images=torch.stack(images), cameras=torch.stack(cameras), files=files,
                           q=torch.tensor(np.asarray(poses)), t=torch.tensor(np.asarray(translations)),
                           joints=torch.tensor(np.asarray(joints)),
                           base=torch.tensor([pairs[r['family'], 'base'] for r in rows]))


@torch.no_grad()
def image_features(locator, images):
    shape = images.shape[:-3]
    p, c, r = [], [], []
    # Reuse the original frozen locator and retain the spatial tensor entering its heatmap head.
    captured = []
    handle = locator.location.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0][:, :24]))
    try:
        for group in images.flatten(0, -4).split(24):
            maps, visibility = locator(lift.normalize(group))
            spatial = F.avg_pool2d(captured.pop(), 3, stride=1, padding=1, count_include_pad=False)
            pixels = decode_pixels(maps)
            mid = .5 * (pixels + pixels[:, (2, 3, 4, 5, 2, 3)])
            samples = torch.cat((pixels, mid), dim=1)[:, :, None] * 2. - 1.
            features = F.grid_sample(spatial, samples, align_corners=False).squeeze(-1).transpose(1, 2)
            p.append(pixels)
            c.append(visibility.sigmoid())
            r.append(torch.cat(features.chunk(2, dim=1), dim=-1))
    finally:
        handle.remove()
    return tuple(torch.cat(group).unflatten(0, shape) for group in (p, c, r))


@torch.no_grad()
def spatial_inputs(pixels, certainty, features, cameras, body, base, stats):
    certainty = torch.where(((pixels >= 0.) & (pixels < 1.)).all(-1), certainty, 0.)
    rot = cameras[..., :9].unflatten(-1, (3, 3))
    center = -torch.einsum('bvji,bvj->bvi', rot, cameras[..., 9:12])
    xy = (pixels - cameras[:, :, None, 14:16]) / cameras[:, :, None, 12:14]
    cam_ray = torch.cat((xy, torch.ones_like(xy[..., :1])), dim=-1)
    rays = F.normalize(torch.einsum('bvcd,bvjc->bvjd', rot, cam_ray), dim=-1)
    centers = center[:, :, None, :].expand(*rays.shape)
    observations = torch.cat((features, 2. * pixels - 1., rays, centers * .5, certainty[..., None]), dim=-1)
    weights = torch.where(certainty >= .20, certainty.square(), 0.)
    first, _ = triangulate_joints(pixels, cameras, weights)
    projection, _ = project_joints(first, cameras)
    robust = weights * (.025 / (projection - pixels).norm(dim=-1).clamp_min(.025))
    target, valid = triangulate_joints(pixels, cameras, robust)
    weight = torch.where(valid, weights.amax(1), 0.)
    q, t = lift.decode(base(pixels, certainty, cameras), stats)
    joints = reconstruct_joints(body, q, t)
    shoulders = joints[:, (16, 17)]
    relative = (target - shoulders[:, (0, 1, 0, 1, 0, 1)]) / .35
    measured = torch.cat((torch.where(valid[..., None], relative.clamp(-3., 3.), 0.), valid[..., None]), dim=-1)
    context = torch.cat((measured.flatten(1), q[:, TORSO].flatten(1), shoulders.flatten(1) * 2.), dim=1)
    return observations, context, q, t, target, weight


@torch.no_grad()
def features(data, locator, body, base, stats):
    pixels, certainty, visible_features = image_features(locator, data.images)
    combos = torch.tensor(list(combinations(range(data.cameras.shape[1]), 3)))
    shape = (len(data.rows), len(STYLE), len(combos))
    indices = torch.cartesian_prod(*(torch.arange(n) for n in shape))
    out = []
    for batch in indices.split(160):
        row, look, triple = (x[:, None] for x in batch.unbind(dim=1))
        view = combos[triple[:, 0]]
        out.append(spatial_inputs(pixels[row, look, view], certainty[row, look, view], visible_features[row, look, view],
                                  data.cameras[row, view], body, base, stats))
    packed = [torch.cat(group).unflatten(0, shape) for group in zip(*out)]
    return SimpleNamespace(tokens=packed[0], context=packed[1], q=packed[2], t=packed[3], observed=packed[4],
                           weight=packed[5], combos=combos, source=data)


def loss_step(model, batch, body, chair, rows, looks, triples):
    source = batch.source
    ids = (rows, looks, triples)
    angles = model(batch.tokens[ids], batch.context[ids])
    q = apply_rotations(batch.q[ids], angles)
    predicted = reconstruct_joints(body, q, batch.t[ids])[:, ARMS]
    truth = source.joints[rows]
    joints_3d = F.smooth_l1_loss(predicted[:, 2:] / .10, truth[:, 2:] / .10, beta=.2)
    ref = (source.base[rows], looks, triples)
    ref_angles = model(batch.tokens[ref], batch.context[ref])
    ref_joints = reconstruct_joints(body, apply_rotations(batch.q[ref], ref_angles), batch.t[ref])[:, ARMS]
    movement = (predicted[:, 4:] - ref_joints[:, 4:]) / .10
    target_move = (truth[:, 4:] - source.joints[source.base[rows], 4:]) / .10
    paired = F.smooth_l1_loss(movement, target_move, beta=.2)
    views = batch.combos[triples]
    cameras = source.cameras[rows[:, None], views]
    pixel, depth = project_joints(truth, cameras)
    found = (depth > .02) & ((pixel >= 0.) & (pixel < 1.)).all(-1)
    rotation = cameras[..., :9].unflatten(-1, (3, 3))
    camera_center = -torch.einsum('bvji,bvj->bvi', rotation, cameras[..., 9:12])[:, :, None]
    boxes = [(b['min'], b['max']) for b in chair['collision_boxes']]
    visible = found & ~lift._box_occlusion(camera_center, truth[:, None] - camera_center, boxes)
    projection, _ = project_joints(predicted, cameras)
    error = F.smooth_l1_loss((projection-pixel) / .06, torch.zeros_like(pixel), beta=.2, reduction='none').mean(-1)
    reproj = (error[:, :, 2:] * visible[:, :, 2:]).sum() / visible[:, :, 2:].sum().clamp_min(1.)
    target_rotations = axis_angle_to_matrix(source.q[rows, 16:20])
    angle_error = F.smooth_l1_loss(axis_angle_to_matrix(angles), target_rotations, beta=.2)
    return joints_3d + .45 * paired + .20 * reproj + .12 * angle_error


def measure(data, joints):
    target = data.joints
    wrist_error = (joints[:, 4:] - target[:, 4:]).norm(dim=-1).mean().item() * 1000
    elbow_error = (joints[:, 2:4] - target[:, 2:4]).norm(dim=-1).mean().item() * 1000
    shoulder_error = (joints[:, :2] - target[:, :2]).norm(dim=-1).mean().item() * 1000
    shifts, hit, errors = [], 0, []
    for index, row in enumerate(data.rows):
        if row['action'] == 'base':
            continue
        seed = data.base[index]
        true = target[index, 4:] - target[seed, 4:]
        learned = joints[index, 4:] - joints[seed, 4:]
        side = int(true.norm(dim=-1).argmax())
        a, b = true[side], learned[side]
        ratio = (a @ b).item() / max(a.square().sum().item(), 1e-8)
        error = (a-b).norm().item() * 1000
        passed = ratio >= .5 and error <= 80.
        shifts.append({'id':row['id'], 'action':row['action'], 'side':('left','right')[side],
                       'truth_shift_mm':a.norm().item()*1000, 'projected_ratio':ratio,
                       'displacement_error_mm':error, 'passed':passed})
        hit += passed
        errors.append(error)
    return dict(wrist_error_mm=wrist_error, elbow_error_mm=elbow_error, shoulder_error_mm=shoulder_error,
                reach_pairs=len(shifts), reach_recovered=hit, displacement_error_mm=sum(errors)/len(errors), reaches=shifts)


@torch.no_grad()
def eval_direct(model, data, body, look, view=0):
    new = model(data.tokens[:, look, view], data.context[:, look, view])
    q = apply_rotations(data.q[:, look, view], new)
    return q, reconstruct_joints(body, q, data.t[:, look, view])[:, ARMS]


def upper(args):
    info = app.read(UPPER_ROOT / 'training.json')
    file = UPPER_ROOT / 'weights.pt'
    if info['weights_sha256'] != lift.digest(file):
        raise ValueError('Original spatial encoder changed')
    return lift.load_locator(file, 'cpu').requires_grad_(False).eval()


def distinct_views(a, b):
    ray = a.cameras[0, :, :12]
    other = b.cameras[0, :, :12]
    if torch.isclose(ray[:, None], other[None], rtol=0, atol=1e-5).all(-1).any():
        raise ValueError('Unexpected shared camera positions across data splits')


def common_runtime(args):
    body, chair, _, base, stats = lift.setup(args.project)
    contact = lift.previous_contact(args.project, body, chair, base, stats)
    return body, chair, contact, stats


def fit(args):
    pilot = args.phase == 'pilot'
    if not pilot and not app.read(args.output / 'pilot/training.json')['pilot_passed']:
        raise ValueError('Run and pass the matched four-family pilot before training')
    reference = args.study / 'references'
    manifest = 'examples_pilot.json' if pilot else 'examples_dev.json'
    train = capture(args, select_rows(reference, manifest, 'train', 4 if pilot else 20), 'train')
    val = train if pilot else capture(args, select_rows(reference, manifest, 'val', 4), 'val')
    if not pilot:
        if {r['family'] for r in train.rows} & {r['family'] for r in val.rows}:
            raise ValueError('Training and validation share a pose family')
        distinct_views(train, val)
    out = args.output / ('pilot' if pilot else 'direct')
    out.mkdir(parents=True, exist_ok=False)
    files = [*train.files, *val.files, reference / manifest]
    lock = out / 'development_sha256.json'
    lift.write_json(lock, shared.signature(args.project, files))
    body, chair, base, stats = common_runtime(args)
    locator = upper(args)
    train_features = features(train, locator, body, base, stats)
    val_features = train_features if pilot else features(val, locator, body, base, stats)
    torch.manual_seed(SEED)
    model = ArmPoseNet(train.q[:, 16:20].mean(0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.003)
    rng = torch.Generator().manual_seed(SEED + 2)
    best, best_score, log = None, float('inf'), []
    for step in range(1, args.steps + 1):
        rows = torch.randint(len(train.rows), (8,), generator=rng)
        looks = shared.balanced_styles(len(rows), rng)
        triples = torch.randint(len(train_features.combos), (8,), generator=rng)
        loss = loss_step(model, train_features, body, chair, rows, looks, triples)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite arm training loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5., error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            criterion = {}
            for look, style in enumerate(STYLE):
                _, joints = eval_direct(model, val_features, body, look)
                criterion[style] = {k:v for k,v in measure(val, joints).items() if k != 'reaches'}
            score = sum(r['displacement_error_mm'] + .4*r['wrist_error_mm'] + .2*r['elbow_error_mm']
                        for r in criterion.values()) / len(criterion)
            row = dict(step=step, train_loss=loss.item(), selection_loss=score, validation=criterion)
            log.append(row)
            print(args.phase, row, flush=True)
            if score < best_score:
                best_score = score
                best = {k:v.clone() for k,v in model.state_dict().items()}
    chosen = min(log, key=lambda r: r['selection_loss'])
    model.load_state_dict(best)
    weight = out / 'weights.pt'
    torch.save(best, weight)
    passed = all(r['reach_recovered'] >= 12 for r in chosen['validation'].values()) if pilot else None
    lift.write_json(out / 'training.json', dict(phase=args.phase, steps=args.steps, selected=chosen, history=log,
                   pilot_passed=passed, weights_sha256=lift.digest(weight), development_sha256=lift.digest(lock),
                   upper_sha256=lift.digest(UPPER_ROOT/'weights.pt'), seed=SEED))
    print(args.phase, 'selected', chosen, 'pilot_passed', passed, flush=True)


def model_from_disk(args, *, audit_development=False):
    location = args.output / 'direct'
    meta = app.read(location / 'training.json')
    checkpoint, manifest = location / 'weights.pt', location / 'development_sha256.json'
    if meta['weights_sha256'] != lift.digest(checkpoint):
        raise ValueError('Frozen direct arm weights changed')
    if meta['upper_sha256'] != lift.digest(UPPER_ROOT/'weights.pt'):
        raise ValueError('Model and image encoder no longer match')
    if audit_development:
        if meta['development_sha256'] != lift.digest(manifest):
            raise ValueError('Frozen development manifest changed')
        if any(lift.digest(args.project/path) != sha for path, sha in app.read(manifest).items()):
            raise ValueError('A development input changed after checkpoint selection')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = ArmPoseNet(state['mean']).eval()
    model.load_state_dict(state)
    return model


@torch.no_grad()
def full_mesh_checks(body, chair, q, t):
    found = []
    for pose, position in zip(q, t, strict=True):
        vertices, _ = body(pose, position)
        check = assess_mesh(vertices.numpy(), body.faces, chair, body.template)
        chair_hit = bool(check['components_enclosed_by_human_mesh'] or any(check['intersecting_triangles_by_component'].values())
                         or check['maximum_sampled_penetration_mm'] > .1)
        found.append({'chair_intersection':chair_hit, 'floor_penetration_mm':check['ground_penetration_mm'],
                      'minimum_seat_gap_mm':min((x for x in check['seat_gap_mm'].values() if x is not None), default=None)})
    return dict(poses=len(found), chair_cases=sum(r['chair_intersection'] for r in found),
                floor_cases=sum(r['floor_penetration_mm']>.1 for r in found), cases=found)


@torch.no_grad()
def assess(args):
    from arm_ik import solve_arm_ik

    model = model_from_disk(args, audit_development=True)
    reference = args.study / 'references'
    test = capture(args, select_rows(reference, 'examples.json', 'test', 8), 'holdout')
    dev = reference / 'examples_dev.json'
    for role, count in (('train', 20), ('val', 4)):
        old = select_rows(reference, dev.name, role, count)
        if {r['family'] for r in old} & {r['family'] for r in test.rows}:
            raise ValueError('Evaluation reuses a development pose family')
        rid = old[0]['id']
        cam = args.study/'captures/plain/cases'/rid/'views/cameras.json'
        prior = SimpleNamespace(cameras=torch.stack([lift.camera_vector(r) for r in app.read(cam)])[None])
        distinct_views(prior, test)
    lift.write_json(args.output / 'assessment_sha256.json', shared.signature(args.project, [*test.files, reference/'examples.json']))
    body, chair, base, stats = common_runtime(args)
    data = features(test, upper(args), body, base, stats)
    result, wrists = {}, {}
    true_torso = apply_rotations(test.q, data.q[:, 0, 0, 16:20])
    ideal = solve_arm_ik(body, true_torso, test.t, test.joints[:, 2:], torch.ones(len(test.rows), 4))
    reference_oracle = measure(test, reconstruct_joints(body, ideal, test.t)[:, ARMS])
    result['oracle_reference_torso'] = {k:v for k,v in reference_oracle.items() if k != 'reaches'}
    for look, style in enumerate(STYLE):
        q0, t0 = data.q[:, look, 0], data.t[:, look, 0]
        direct, fit = eval_direct(model, data, body, look)
        inverse = solve_arm_ik(body, q0, t0, data.observed[:, look, 0, 2:], data.weight[:, look, 0, 2:])
        predicted_torso = solve_arm_ik(body, q0, t0, test.joints[:, 2:], torch.ones(len(test.rows), 4))
        choices = {'previous':q0, 'ik':inverse, 'direct':direct}
        result[style], wrists[style] = {}, {}
        for name, q in choices.items():
            if not (torch.equal(q[:, :16], q0[:, :16]) and torch.equal(q[:, 20:], q0[:, 20:])):
                raise ValueError('Arm comparison updated other joints')
            joints = fit if name == 'direct' else reconstruct_joints(body, q, t0)[:, ARMS]
            wrists[style][name] = joints[:, 4:]
            score = measure(test, joints)
            geometry = full_mesh_checks(body, chair, q, t0)
            result[style][name] = dict(score=score, geometry=geometry)
            print(style, name, {k:v for k,v in score.items() if k != 'reaches'},
                  {k:v for k,v in geometry.items() if k != 'cases'}, flush=True)
        oracle = measure(test, reconstruct_joints(body, predicted_torso, t0)[:, ARMS])
        result[style]['oracle_predicted_torso'] = {k:v for k,v in oracle.items() if k != 'reaches'}
        lift.write_json(args.output/'evaluation.json', result)
    result['paired_appearance_wrist_drift_mm'] = {name: (1000.*(wrist-wrists['varied'][name]).norm(dim=-1).mean().item())
                                                for name,wrist in wrists['plain'].items()}
    lift.write_json(args.output/'evaluation.json', result)


@torch.no_grad()
def predict(args):
    if args.case is None or args.destination is None:
        raise ValueError('Use --case and --destination for three-image inference')
    dest = args.destination.resolve()
    if not dest.is_relative_to(args.project) or dest.exists():
        raise ValueError('Choose a new output directory inside Azimuth')
    case = args.case.resolve()
    records = sorted(app.read(case/'cameras.json'), key=lambda row: row['id'])
    if len(records) != 3 or len({r['id'] for r in records}) != 3:
        raise ValueError('Expected three distinct calibrated views')
    body, chair, base, stats = common_runtime(args)
    images = frames(case, records)[None]
    p, c, local = image_features(upper(args), images)
    camera = torch.stack([lift.camera_vector(r) for r in records])[None]
    tokens, context, q0, t0, _, _ = spatial_inputs(p, c, local, camera, body, base, stats)
    q = apply_rotations(q0, model_from_disk(args)(tokens, context))
    lift.export(dest, body, q[0], t0[0])
    mesh = full_mesh_checks(body, chair, q, t0)
    lift.write_json(dest/'checks.json', dict(mesh=mesh, cameras=[r['id'] for r in records]))
    print(mesh, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('pilot','train','assess','predict'))
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, default=STUDY/'results')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--case', type=Path)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    args.project, args.study, args.output = [p.resolve() for p in (args.project,args.study,args.output)]
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.phase in ('pilot','train'):
        if args.steps < 1:
            parser.error('Training requires positive steps')
        fit(args)
    elif args.phase == 'assess':
        assess(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
