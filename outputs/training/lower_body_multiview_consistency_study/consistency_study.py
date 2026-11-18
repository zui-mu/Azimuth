"""Paired two-dimensional and multi-view supervision for Azimuth feet."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch


STUDY = Path(__file__).resolve().parent
RESOLUTION = STUDY.with_name('lower_body_resolution_study')
MATERIAL = STUDY.with_name('lower_body_material_contact_study')
sys.path.insert(0, str(RESOLUTION))
import resolution_study as shared
from resolution_study import app, lift, FloorHead, sole_geometry, STYLES, LOWER_SIZE
from azimuth.body import load_pose
from azimuth.collision import _body_regions
from lift_mesh import LiftMeshRefiner


MODES = ('image', 'multiview')
SEED = 20261121
VIEWS = {'train': 9, 'val': 5, 'holdout': 3}
INITIAL = RESOLUTION / 'results/low/weights.pt'


def compare_calibration(records):
    keys = ('id', 'K', 'R', 't', 'width', 'height', 'distortion', 'split')
    return [tuple(r.get(k) for k in keys) for r in records]


def capture(study, references, rows, body, chair, role):
    cameras, crop_cameras, sizes = [], [], []
    points, poses, translations, files = [], [], [], []
    full, lower = {s: [] for s in STYLES}, {s: [] for s in STYLES}
    regions = _body_regions(body.template)
    baseline = None
    for row in rows:
        relative = Path('cases') / row['id'] / 'views'
        for style in STYLES:
            folder = study / 'captures' / style / relative
            records = sorted(app.read(folder / 'cameras.json'), key=lambda r: r['id'])
            if len(records) != VIEWS[role] or any(r['split'] != role for r in records) or len({r['id'] for r in records}) != len(records):
                raise ValueError(f'Unexpected camera role or count for {row["id"]}/{style}')
            if baseline is None:
                baseline = compare_calibration(records)
            elif compare_calibration(records) != baseline:
                raise ValueError(f'{role} cases must share a calibrated rig')
            frame, crop, cam, cut, dimensions = [], [], [], [], []
            for record in records:
                image = shared.image(folder, record)
                region = lift.crop_for_camera(record)
                pixels = image.crop(region).resize(LOWER_SIZE, Image.Resampling.LANCZOS)
                frame.append(lift.image_tensor(image))
                crop.append(torch.from_numpy(np.array(pixels).transpose(2, 0, 1).copy()))
                cam.append(lift.camera_vector(record))
                cut.append(lift.calibrated_crop(record, region))
                dimensions.append((region[2] - region[0], region[3] - region[1]))
                files.append(folder / record['image'])
            files.append(folder / 'cameras.json')
            if style == STYLES[0]:
                cameras.append(torch.stack(cam))
                crop_cameras.append(torch.stack(cut))
                sizes.append(dimensions)
            full[style].append(torch.stack(frame))
            lower[style].append(torch.stack(crop))
        stem = references / 'cases' / row['id'] / 'reference'
        q, t = load_pose(stem / 'pose.npz')
        poses.append(q)
        translations.append(t)
        points.append(app.points_from_mesh(stem / 'mesh.npz', regions))
        files.extend((stem / 'pose.npz', stem / 'mesh.npz'))
    cameras, crop_cameras = torch.stack(cameras), torch.stack(crop_cameras)
    points = torch.tensor(np.asarray(points), dtype=torch.float32)
    projected, depth = lift.project_joints(points, crop_cameras)
    framed = (depth > .01) & ((projected >= 0.) & (projected < 1.)).all(-1)
    rotation = crop_cameras[..., :9].unflatten(-1, (3, 3))
    origins = -torch.einsum('bvji,bvj->bvi', rotation, crop_cameras[..., 9:12])[:, :, None]
    bounds = [(box['min'], box['max']) for box in chair['collision_boxes']]
    visible = framed & ~lift._box_occlusion(origins, points[:, None] - origins, bounds)
    state = torch.tensor([lift.STATES.index(r['state']) for r in rows])
    heights = torch.tensor([[r['height_mm'][side] / 1000. for side in lift.SIDES] for r in rows])
    return SimpleNamespace(rows=rows, full={s: torch.stack(full[s]) for s in STYLES},
                           lower={s: torch.stack(lower[s]) for s in STYLES}, cameras=cameras, crop_cameras=crop_cameras,
                           sizes=torch.tensor(sizes), points=points, pixels=projected, visible=visible, framed=framed,
                           q=torch.tensor(np.asarray(poses)), t=torch.tensor(np.asarray(translations)),
                           labels=state, heights=heights, files=files)


def selected_rows(reference, role, count):
    rows = [r for r in app.read(reference / 'examples.json')['examples'] if r['split'] == role]
    families = {r['family'] for r in rows}
    if len(rows) != 3 * count or len(families) != count or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Expected {count} complete matched {role} pose families')
    for family in families:
        states = sorted(r['state'] for r in rows if r['family'] == family)
        if states != sorted(lift.STATES):
            raise ValueError(f'Invalid states for {family}')
    return rows


def distinct_cameras(first, second):
    # The first camera vector contains the world-to-camera extrinsics before intrinsics.
    a = first.cameras[0, :, :12]
    b = second.cameras[0, :, :12]
    if torch.isclose(a[:, None], b[None, :], atol=1e-5, rtol=0.).all(-1).any():
        raise ValueError('Camera extrinsics overlap across roles')


def initialize(chair):
    info = app.read(INITIAL.with_name('training.json'))
    if lift.digest(INITIAL) != info['weights_sha256']:
        raise ValueError('Frozen initialization changed')
    state = torch.load(INITIAL, map_location='cpu', weights_only=True)
    if state['floor_z'] != chair['floor_z']:
        raise ValueError('Floor plane changed since prior experiment')
    locator, head = lift.lower_locator(), FloorHead(chair['floor_z'])
    locator.load_state_dict(state['locator'])
    head.load_state_dict(state['head'])
    return locator, head


def paired_terms(logits, certainty, capture, rows, views, geometric):
    from multiview_loss import multiview_loss

    target = capture.pixels[rows, views]
    visible = capture.visible[rows, views]
    framed = capture.framed[rows, views]
    pixel, confidence = lift.loss_components(logits.flatten(0, 1), certainty.flatten(0, 1),
                                            target.flatten(0, 1), visible.flatten(0, 1), framed.flatten(0, 1))
    vision = pixel + .20 * confidence
    if geometric:
        extra, diagnostics = multiview_loss(logits, capture.crop_cameras[rows, views], capture.points[rows[:, 0]], visible)
    else:
        extra, diagnostics = vision.new_zeros(()), {}
    return vision, extra, diagnostics


@torch.no_grad()
def validation_objective(locator, val):
    combos = torch.tensor(((0, 2, 4), (0, 1, 3), (1, 3, 4)))
    poses = torch.arange(len(val.rows)).repeat_interleave(len(combos))
    cameras = combos.repeat(len(val.rows), 1)
    report = {}
    for style in STYLES:
        batches = val.lower[style].flatten(0, 1).split(8)
        predictions = [locator(lift.normalize(batch)) for batch in batches]
        logits, conf = [torch.cat(v).unflatten(0, val.lower[style].shape[:2]) for v in zip(*predictions)]
        vision_scores, geometry_scores = [], []
        for pose, view in zip(poses.split(4), cameras.split(4)):
            row = pose[:, None]
            vision, geo, _ = paired_terms(logits[row, view], conf[row, view], val, row, view, True)
            vision_scores.append(vision)
            geometry_scores.append(geo)
        report[style] = {'image_loss': torch.stack(vision_scores).mean().item(),
                         'geometry_loss': torch.stack(geometry_scores).mean().item()}
    objective = sum(v['image_loss'] + v['geometry_loss'] for v in report.values()) / len(report)
    return objective, report


def fit_locator(args, model, train, val):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045)
    combos = torch.tensor(list(combinations(range(VIEWS['train']), 3)))
    images = torch.stack([train.lower[s] for s in STYLES])
    pose_rng, view_rng, appearance_rng = [torch.Generator().manual_seed(SEED + k) for k in range(3)]
    best, best_value, history = None, float('inf'), []
    for step in range(1, args.locator_steps + 1):
        model.train()
        poses = torch.randint(len(train.rows), (4,), generator=pose_rng)[:, None]
        views = combos[torch.randint(len(combos), (4,), generator=view_rng)]
        styles = shared.balanced_styles(len(poses), appearance_rng)[:, None]
        batch = images[styles, poses, views]
        maps, confidence = [v.unflatten(0, (len(poses), 3)) for v in model(lift.normalize(batch.flatten(0, 1)))]
        image_loss, geometry_loss, components = paired_terms(maps, confidence, train, poses, views, args.mode == 'multiview')
        loss = image_loss + geometry_loss
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10., error_if_nonfinite=True)
        optimizer.step()
        if step % 75 == 0 or step == args.locator_steps:
            model.eval()
            value, metrics = validation_objective(model, val)
            row = dict(step=step, loss=loss.item(), image_loss=image_loss.item(), geometry_loss=geometry_loss.item(),
                       valid_triangulations=components.get('triangulated', torch.tensor(0)).item(),
                       objective=value, validation=metrics)
            history.append(row)
            print(args.mode, 'locator', row, flush=True)
            if value < best_value:
                best = {k: v.clone() for k, v in model.state_dict().items()}
                best_value = value
    model.load_state_dict(best)
    return model.eval(), history


def train(args):
    from resolution_gate import calibrate_gate

    torch.manual_seed(SEED)
    out = args.output / args.mode
    out.mkdir(parents=True, exist_ok=False)
    train_ref, valve = MATERIAL / 'references', args.study / 'references'
    body, chair, upper, base, _ = lift.setup(args.project)
    train_rows = selected_rows(train_ref, 'train', 8)
    val_rows = selected_rows(valve, 'val', 4)
    train_data = capture(args.study, train_ref, train_rows, body, chair, 'train')
    val = capture(args.study, valve, val_rows, body, chair, 'val')
    distinct_cameras(train_data, val)
    files = [*train_data.files, *val.files, train_ref / 'examples.json', valve / 'examples.json']
    manifest = out / 'development_sha256.json'
    lift.write_json(manifest, shared.signature(args.project, files))
    prior = train_data.points[train_data.labels == 0].mean(0)
    locator, head = initialize(chair)
    locator, history = fit_locator(args, locator, train_data, val)
    known, validation = (shared.feature_batches(d, upper, locator, base, prior) for d in (train_data, val))
    head, selected = shared.fit_head(head, known, validation, prior, args.head_steps)
    with torch.no_grad():
        evidence = [shared.evidence(head, validation[style], prior, chair['floor_z'])[2] for style in STYLES]
        merged = {key: torch.cat([item[key] for item in evidence]) for key in evidence[0]}
        gate, gate_report = calibrate_gate(merged, torch.cat([validation[s].labels for s in STYLES]))
    weights = out / 'weights.pt'
    torch.save(dict(locator=locator.state_dict(), head=head.state_dict(), prior=prior, floor_z=chair['floor_z']), weights)
    lift.write_json(out / 'training.json', dict(mode=args.mode, seed=SEED, locator_steps=args.locator_steps,
                    head_steps=args.head_steps, locator=history, selected=selected, gate=gate, gate_validation=gate_report,
                    weights_sha256=lift.digest(weights), development_sha256=lift.digest(manifest),
                    initialization_sha256=lift.digest(INITIAL)))
    print(args.mode, 'head', selected, 'gate', gate, 'gate_validation', gate_report, flush=True)


def camera_sample(args, rows):
    case = args.study / 'captures/standard/cases' / rows[0]['id'] / 'views/cameras.json'
    return SimpleNamespace(cameras=torch.stack([lift.camera_vector(c) for c in app.read(case)])[None])


@torch.no_grad()
def assess(args):
    from resolution_gate import apply_gate, summarize_gate

    body, chair, upper, base, stats = lift.setup(args.project)
    refs = args.study / 'references'
    test_rows = selected_rows(refs, 'test', 8)
    train_rows = selected_rows(MATERIAL / 'references', 'train', 8)
    val_rows = selected_rows(refs, 'val', 4)
    pose_sets = [{r['family'] for r in rows} for rows in (train_rows, val_rows, test_rows)]
    if any(a & b for a, b in combinations(pose_sets, 2)):
        raise ValueError('Pose family crosses camera roles')
    models = {s: shared.load_model(args, s, chair) for s in MODES}
    data = capture(args.study, refs, test_rows, body, chair, 'holdout')
    for rows in (train_rows, val_rows):
        distinct_cameras(data, camera_sample(args, rows))
    lift.write_json(args.output / 'assessment_sha256.json', shared.signature(args.project, [*data.files, refs / 'examples.json']))
    result = {}
    for mode in MODES:
        locator, head, prior, params = models[mode]
        features = shared.feature_batches(data, upper, locator, base, prior)
        result[mode] = {}
        for style, pair in features.items():
            logits, height, rays = shared.evidence(head, pair, prior, chair['floor_z'])
            ready = apply_gate(rays, params)
            classified = logits.argmax(1)
            low = (data.labels > 0) & (data.heights.amax(1) < .020)
            small_correct = (classified == data.labels) & low
            err = ((pair.xy - data.pixels) * data.sizes[:, :, None]).norm(dim=-1)
            _, sole_z, valid = sole_geometry(pair.leg, prior, chair['floor_z'])
            valid = valid.reshape(-1, 2, 2).all(-1)
            z_error = ((sole_z.reshape(-1, 2, 2).amin(-1) - data.heights).abs() * 1000)[valid]
            summary = lift.scored(logits, height, data.labels, data.heights)
            summary.update(keypoint_error_px=err[data.framed].mean().item(), valid_foot_soles=int(valid.sum()),
                           sole_height_error_mm=z_error.mean().item() if len(z_error) else None,
                           foot_stations_with_two_consistent_rays=int((rays['pair_error_mm'] <= 12.).sum()),
                           all_foot_stations=rays['pair_error_mm'].numel(), small_lift_correct=int(small_correct.sum()),
                           small_lift_total=int(low.sum()), small_lift_accepted_correct=int((small_correct & ready).sum()))
            print(mode, style, 'head', summary, flush=True)
            scores = SimpleNamespace(logits=logits, height=height, ankle=pair.ankles, ankle_valid=pair.valid, use=ready)
            mesh = app.mesh_scores(args, style, data, scores, pair.upper_xy, pair.upper_conf, body, chair, base, stats)
            result[mode][style] = dict(head=summary, gate=summarize_gate(rays, data.labels, ready), mesh=mesh)
            print(mode, style, 'mesh', {k: v for k, v in mesh.items() if k != 'examples'}, flush=True)
            lift.write_json(args.output / 'evaluation.json', result)


@torch.no_grad()
def diagnose(args):
    """Measure per-camera localization and a frozen truth-point substitution."""
    from resolution_gate import apply_gate, make_evidence, summarize_gate

    sealed = app.read(args.output / 'assessment_sha256.json')
    if any(lift.digest(args.project / file) != stamp for file, stamp in sealed.items()):
        raise ValueError('Diagnostic requires unchanged evaluation inputs')
    body, chair, upper, base, _ = lift.setup(args.project)
    reference = args.study / 'references'
    rows = selected_rows(reference, 'test', 8)
    data = capture(args.study, reference, rows, body, chair, 'holdout')
    seeds = {mode: shared.load_model(args, mode, chair) for mode in MODES}
    earlier = SimpleNamespace(project=args.project, output=RESOLUTION / 'results')
    seeds['previous_low'] = shared.load_model(earlier, 'low', chair)
    cams = args.study / 'captures/standard/cases' / rows[0]['id'] / 'views/cameras.json'
    cameras = sorted(r['id'] for r in app.read(cams))
    floor_z = chair['floor_z']
    summary = {}
    for mode, (locator, head, prior, params) in seeds.items():
        summary[mode] = {}
        for style, pair in shared.feature_batches(data, upper, locator, base, prior).items():
            foot_error = ((pair.xy[:, :, 6:] - data.pixels[:, :, 6:]) * data.sizes[:, :, None]).norm(dim=-1)
            framed = data.framed[:, :, 6:]
            pixel_per_camera = {camera: foot_error[:, i][framed[:, i]].mean().item() for i, camera in enumerate(cameras)}
            logits, heights, evidence = shared.evidence(head, pair, prior, floor_z)
            gate = apply_gate(evidence, params)
            measured = {'head': lift.scored(logits, heights, data.labels, data.heights),
                        'gate': summarize_gate(evidence, data.labels, gate), 'foot_pixels': pixel_per_camera,
                        'fixed_gate_comparison': {name: summarize_gate(evidence, data.labels, apply_gate(evidence, policy))
                                                  for name, policy in (('previous_low', seeds['previous_low'][3]),
                                                                       ('image', seeds['image'][3]))}}
            if mode == 'multiview':
                xyz, _, valid = lift.lower_geometry(data.pixels, data.visible.float(), data.crop_cameras, prior)
                projected_logits, estimated = head(pair.arm, xyz, prior)
                projected_evidence = make_evidence(projected_logits, estimated, xyz, valid, data.pixels,
                                                   data.visible.float(), data.crop_cameras, prior, floor_z)
                accepted = apply_gate(projected_evidence, params)
                measured['truth_2d'] = {'head': lift.scored(projected_logits, estimated, data.labels, data.heights),
                                       'gate': summarize_gate(projected_evidence, data.labels, accepted)}
            summary[mode][style] = measured
            print(mode, style, measured, flush=True)
    lift.write_json(args.output / 'camera_diagnostic.json', summary)


@torch.no_grad()
def predict(args):
    """Fit an experimental mesh from exactly three pictures and camera records."""
    from resolution_gate import apply_gate

    if args.case is None or args.destination is None or not args.mode:
        raise ValueError('Predict requires --case, --destination and --mode')
    destination = args.destination.resolve()
    if not destination.is_relative_to(args.project) or destination.exists():
        raise ValueError('Choose a new destination directory inside the project')
    records = sorted(app.read(args.case / 'cameras.json'), key=lambda r: r['id'])
    if len(records) != 3 or len({r['id'] for r in records}) != 3:
        raise ValueError('Prediction requires three distinct calibrated photographs')
    full, lower, cameras, cropped = [], [], [], []
    for record in records:
        if np.any(np.asarray(record.get('distortion', 0)) != 0):
            raise ValueError('Use undistorted RGB images with matching camera calibration')
        rgb = shared.image(args.case, record)
        region = lift.crop_for_camera(record)
        pixels = rgb.crop(region).resize(LOWER_SIZE, Image.Resampling.LANCZOS)
        full.append(lift.image_tensor(rgb))
        lower.append(torch.from_numpy(np.array(pixels).transpose(2, 0, 1).copy()))
        cameras.append(lift.camera_vector(record))
        cropped.append(lift.calibrated_crop(record, region))
    full, lower, cameras, cropped = [torch.stack(x)[None] for x in (full, lower, cameras, cropped)]
    body, chair, upper, base, stats = lift.setup(args.project)
    locator, head, prior, params = shared.load_model(args, args.mode, chair)
    xy, conf = lift.all_landmarks(upper, full)
    local, visibility = lift.all_landmarks(locator, lower)
    arm = base.evidence(xy, conf, cameras)['features'].flatten(1)
    leg, ankles, valid = lift.lower_geometry(local, visibility, cropped, prior)
    features = SimpleNamespace(arm=arm, leg=leg, valid=valid, xy=local, quality=visibility, cam=cropped)
    logits, height, rays = shared.evidence(head, features, prior, chair['floor_z'])
    prediction = lift.STATES[logits.argmax(1).item()]
    passed = bool(apply_gate(rays, params).item())
    raw_q, raw_t = lift.decode(base(xy, conf, cameras), stats)
    solver = LiftMeshRefiner(args.project, body=body, chair=chair)
    candidate_q, candidate_t, diagnosis = lift.into_mesh(solver, raw_q[0], raw_t[0], logits[0], height[0], ankles[0], valid[0])
    confirmed = passed and diagnosis['collision_free'] and diagnosis['seat_supported']
    if confirmed:
        q, t = candidate_q, candidate_t
    else:
        fallback = lift.previous_contact(args.project, body, chair, base, stats)
        safe_q, safe_t = lift.decode(fallback(xy, conf, cameras), stats)
        q, t = safe_q[0], safe_t[0]
    lift.export(destination, body, q, t)
    lift.write_json(destination / 'checks.json', {'model': args.mode, 'camera_ids': [r['id'] for r in records],
                    'raw_decision': prediction, 'decision': prediction if confirmed else 'unknown',
                    'accepted_image_evidence': passed, 'proposed_geometry': diagnosis})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'assess', 'diagnose', 'predict'))
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, default=STUDY / 'results')
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--case', type=Path)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--locator-steps', type=int, default=675)
    parser.add_argument('--head-steps', type=int, default=350)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.project, args.study, args.output = (p.resolve() for p in (args.project, args.study, args.output))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.phase == 'train':
        if not args.mode or min(args.locator_steps, args.head_steps) < 1:
            parser.error('Both mode and positive step budgets are required for training')
        train(args)
    elif args.phase == 'assess':
        assess(args)
    elif args.phase == 'diagnose':
        diagnose(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
