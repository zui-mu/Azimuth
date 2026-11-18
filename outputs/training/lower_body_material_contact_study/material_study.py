"""Controlled appearance and floor-relative pose fits for Azimuth."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


STUDY = Path(__file__).resolve().parent
APPEARANCE = STUDY.with_name('lower_body_appearance_study')
sys.path.insert(0, str(APPEARANCE))
import appearance_study as app
from appearance_study import lift
from azimuth.body import load_pose
from azimuth.collision import _body_regions


STYLES = ('standard', 'body', 'floor', 'both')
MODES = ('standard', 'materials')
SEED = 20261118
ARM_FEATURES = 48


def describe(cameras):
    keys = ('id', 'K', 'R', 't', 'width', 'height', 'distortion', 'split')
    return [tuple(row.get(key) for key in keys) for row in cameras]


def sealed_development(study):
    capture = {}
    for style in STYLES:
        root = study / 'captures' / style
        path = root / 'development_report.json'
        if not path.exists():
            path = root / 'render_report.json'
        capture[style] = lift.digest(path)
    return capture


def development(study, reference, rows, body, chair):
    views, crops = {s: [] for s in STYLES}, {s: [] for s in STYLES}
    cameras, crop_cameras, landmarks = [], [], []
    regions = _body_regions(body.template)
    for row in rows:
        relative = Path('cases') / row['id'] / 'views'
        for style in STYLES:
            folder = study / 'captures' / style / relative
            records = sorted((c for c in app.read(folder / 'cameras.json') if c.get('split') == 'train'), key=lambda c: c['id'])
            if len(records) < 3:
                raise ValueError(f'Three or more synchronized cameras required in {folder}')
            if style == 'standard':
                expected = describe(records)
            elif describe(records) != expected:
                raise ValueError(f'Material variant changed camera calibration: {folder}')
            full, lower, camera, crop_camera = lift.observations(folder, records)
            views[style].append(full)
            crops[style].append(lower)
            if style == 'standard':
                cameras.append(camera)
                crop_cameras.append(crop_camera)
        mesh = reference / 'cases' / row['id'] / 'reference/mesh.npz'
        landmarks.append(app.points_from_mesh(mesh, regions))
    points = torch.tensor(np.asarray(landmarks), dtype=torch.float32)
    crop_cameras = torch.stack(crop_cameras)
    cameras = torch.stack(cameras)
    pixels, depth = lift.project_joints(points, crop_cameras)
    framed = (depth > .01) & ((pixels >= 0) & (pixels < 1)).all(-1)
    rotation = crop_cameras[..., :9].unflatten(-1, (3, 3))
    origin = -torch.einsum('bvji,bvj->bvi', rotation, crop_cameras[..., 9:12])[:, :, None]
    bounds = [(box['min'], box['max']) for box in chair['collision_boxes']]
    visible = framed & ~lift._box_occlusion(origin, points[:, None] - origin, bounds)
    states = torch.tensor([lift.STATES.index(r['state']) for r in rows])
    heights = torch.tensor([[r['height_mm'][side] / 1000. for side in lift.SIDES] for r in rows])
    return SimpleNamespace(full={s: torch.stack(views[s]) for s in STYLES}, lower={s: torch.stack(crops[s]) for s in STYLES},
                           cameras=cameras, crop_cameras=crop_cameras, points=points, pixels=pixels,
                           visible=visible, framed=framed, labels=states, heights=heights)


def pose_families(reference):
    rows = lift.examples(reference)
    family_counts = {split: len({r['family'] for r in rows if r['split'] == split}) for split in ('train', 'val', 'test')}
    if family_counts != {'train': 8, 'val': 2, 'test': 8}:
        raise ValueError(f'Unexpected grouped data splits: {family_counts}')
    return rows


def exposures(count, generator):
    return (torch.arange(count) % len(STYLES))[torch.randperm(count, generator=generator)]


def fit_locator(args, training, val):
    initial, _, _ = app.read_candidate(APPEARANCE / 'results/mixed/weights.pt')
    model = initial.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065)
    image_tensor = torch.stack([training.lower[style].flatten(0, 1) for style in STYLES])
    validation = {k: v.flatten(0, 1) for k, v in val.lower.items()}
    sample_rng = torch.Generator().manual_seed(SEED)
    factor_rng = torch.Generator().manual_seed(SEED + 1)
    best, best_loss, report = None, float('inf'), []
    for step in range(1, args.locator_steps + 1):
        model.train()
        indices = torch.randint(image_tensor.shape[1], (12,), generator=sample_rng)
        render = exposures(len(indices), factor_rng)
        if args.mode == 'standard':
            render.zero_()
        loss = app.loss_at(model, image_tensor[render, indices], training, indices)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 75 == 0 or step == args.locator_steps:
            model.eval()
            with torch.no_grad():
                validation_scores = {name: torch.stack([app.loss_at(model, rgb[ids], val, ids)
                                     for ids in torch.arange(len(rgb)).split(12)]).mean().item()
                                     for name, rgb in validation.items()}
            score = sum(validation_scores.values()) / len(validation_scores)
            report.append(dict(step=step, training_loss=loss.item(), validation=validation_scores, objective=score))
            print(args.mode, 'locator', report[-1], flush=True)
            if score < best_loss:
                best = {k: v.clone() for k, v in model.state_dict().items()}
                best_loss = score
    model.load_state_dict(best)
    return model.eval(), report


@torch.no_grad()
def triple_features(data, styles, upper, lower, base, prior):
    combos = torch.tensor(list(combinations(range(data.cameras.shape[1]), 3)))
    rows = torch.arange(len(data.labels)).repeat_interleave(len(combos))
    selected = combos.repeat(len(data.labels), 1)
    out = {}
    for style in styles:
        xy, weight = lift.all_landmarks(upper, data.full[style])
        loc, conf = lift.all_landmarks(lower, data.lower[style])
        row = rows[:, None]
        arm = base.evidence(xy[row, selected], weight[row, selected], data.cameras[row, selected])['features'].flatten(1)
        leg, _, _ = lift.lower_geometry(loc[row, selected], conf[row, selected], data.crop_cameras[row, selected], prior)
        out[style] = torch.cat((arm, leg), dim=1)
    return out, data.labels[rows], data.heights[rows]


def predict_head(model, features, prior, floor_relative):
    arm, lower = features[:, :ARM_FEATURES], features[:, ARM_FEATURES:]
    return model(arm, lower, prior) if floor_relative else model(arm, lower)


def fit_head(args, train_data, val_data, prior, chair, *, floor_relative=False):
    torch.manual_seed(SEED)
    if floor_relative:
        from floor_head import FloorHead
        model = FloorHead(chair['floor_z'])
    else:
        model = lift.LiftHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    train_features, labels, heights = train_data
    val_features, val_labels, val_heights = val_data
    image_sets = torch.stack(list(train_features.values()))
    sample_rng = torch.Generator().manual_seed(SEED + 2)
    factor_rng = torch.Generator().manual_seed(SEED + 3)
    best, selection, objective = None, None, float('inf')
    for step in range(1, args.head_steps + 1):
        indices = torch.randint(len(labels), (48,), generator=sample_rng)
        style = exposures(len(indices), factor_rng)
        if len(image_sets) == 1:
            style.zero_()
        x = image_sets[style, indices]
        if floor_relative:
            loss = model.training_loss(x[:, :ARM_FEATURES], x[:, ARM_FEATURES:], prior, labels[indices], heights[indices])
        else:
            logits, estimate = predict_head(model, x, prior, False)
            loss = F.cross_entropy(logits, labels[indices]) + 4 * F.smooth_l1_loss(estimate, heights[indices] / lift.HEIGHT_SCALE)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 25 == 0 or step == args.head_steps:
            with torch.no_grad():
                metrics = {style: lift.scored(*predict_head(model, f, prior, floor_relative), val_labels, val_heights)
                           for style, f in val_features.items()}
            score = app.objective(metrics)
            if score < objective:
                best = {k: v.clone() for k, v in model.state_dict().items()}
                selection = dict(step=step, objective=score, metrics=metrics)
                objective = score
    name = 'floor_relative' if floor_relative else 'categorical'
    print(args.mode, name, selection, flush=True)
    return best, selection


def train(args):
    result = args.output / args.mode
    result.mkdir(parents=True, exist_ok=False)
    reference = args.study / 'references'
    rows = pose_families(reference)
    signature = sealed_development(args.study)
    body, chair, upper, base, _ = lift.setup(args.project)
    train_cap, val_cap = [development(args.study, reference, [r for r in rows if r['split'] == split], body, chair)
                          for split in ('train', 'val')]
    prior = train_cap.points[train_cap.labels == 0].mean(0)
    lower, locator_history = fit_locator(args, train_cap, val_cap)
    styles = STYLES if args.mode == 'materials' else STYLES[:1]
    tr = triple_features(train_cap, styles, upper, lower, base, prior)
    va = triple_features(val_cap, STYLES, upper, lower, base, prior)
    heads = {}
    for relative in ((False, True) if args.mode == 'materials' else (False,)):
        head, selected = fit_head(args, tr, va, prior, chair, floor_relative=relative)
        heads['floor_relative' if relative else 'categorical'] = dict(state=head, selection=selected)
    file = result / 'weights.pt'
    torch.save({'lower': lower.state_dict(), 'heads': heads, 'prior': prior, 'floor_z': chair['floor_z']}, file)
    lift.write_json(result / 'training.json', dict(mode=args.mode, seed=SEED, locator_steps=args.locator_steps,
                   head_steps=args.head_steps, state_initialization=lift.digest(APPEARANCE / 'results/mixed/weights.pt'),
                   development_capture_sha256=signature,
                   references_sha256=lift.digest(reference / 'examples.json'),
                   weights_sha256=lift.digest(file), selected={name: info['selection'] for name, info in heads.items()},
                   training_image_keys=train_cap.lower['standard'].shape[0] * train_cap.lower['standard'].shape[1],
                   training_triples=len(tr[1]), locator_history=locator_history))


def read_models(args):
    from floor_head import FloorHead
    out, validation = {}, {}
    for mode in MODES:
        root = args.output / mode
        metrics = app.read(root / 'training.json')
        path = root / 'weights.pt'
        if lift.digest(path) != metrics['weights_sha256']:
            raise ValueError(f'Frozen checkpoint changed: {mode}')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        locator = lift.lower_locator().eval()
        locator.load_state_dict(checkpoint['lower'])
        for name, info in checkpoint['heads'].items():
            relative = name == 'floor_relative'
            head = (FloorHead(checkpoint['floor_z']) if relative else lift.LiftHead()).eval()
            head.load_state_dict(info['state'])
            tag = 'floor_relative' if relative else mode
            out[tag] = locator, head, checkpoint['prior'], relative
            validation[tag] = info['selection']['objective']
    previous = APPEARANCE / 'results/mixed/weights.pt'
    if lift.digest(previous) != app.read(previous.with_name('training.json'))['weights_sha256']:
        raise ValueError('The previous appearance benchmark changed')
    out['previous_mixed'] = (*app.read_candidate(previous), False)
    return out, validation


@torch.no_grad()
def score_input(data, locator, head, prior, relative, arm, floor_z):
    from floor_head import sole_geometry

    xy, confidence = lift.all_landmarks(locator, data.lower)
    features, ankles, valid = lift.lower_geometry(xy, confidence, data.crop_cameras, prior)
    logits, estimate = head(arm, features, prior) if relative else head(arm, features)
    if relative:
        from floor_head import floor_agreement
        use = floor_agreement(logits, estimate, features, valid, xy, confidence, data.crop_cameras, prior, floor_z)
    else:
        use = app.evidence_decision(logits, estimate, features, valid, xy, confidence, data.crop_cameras, prior)
    pixels, depth = lift.project_joints(data.points.float(), data.crop_cameras)
    framed = ((pixels >= 0) & (pixels < 1)).all(-1) & (depth > .01)
    error = ((pixels - xy) * data.sizes[:, :, None]).norm(dim=-1)
    summary = lift.scored(logits, estimate, data.labels, data.heights)
    state = logits.argmax(1)
    lifted_height = data.heights[torch.arange(len(state)), (data.labels - 1).clamp_min(0)]
    small = (data.labels > 0) & (lifted_height < .020)
    correct = state == data.labels
    _, station_height, station_valid = sole_geometry(features, prior, floor_z)
    valid_feet = station_valid.reshape(-1, 2, 2).all(-1)
    measured_height = station_height.reshape(-1, 2, 2).amin(-1)
    error_3d = (measured_height - data.heights).abs()[valid_feet] * 1000
    summary.update(keypoint_error_px=error[framed].mean().item(), ankle_usable=int(valid.sum()),
                   foot_false_lifts=int(((data.labels == 0) & ~correct).sum()), ground_cases=int((data.labels == 0).sum()),
                   small_lift_correct=int((correct & small).sum()), small_lift_cases=int(small.sum()),
                   accepted_cases=int(use.sum()), accepted_correct=int((correct & use).sum()),
                   triangulated_soles=int(valid_feet.sum()),
                   triangulated_sole_height_mae_mm=error_3d.mean().item() if len(error_3d) else None)
    return SimpleNamespace(logits=logits, height=estimate, ankle=ankles, ankle_valid=valid, use=use, summary=summary)


def merge_mesh_results(first, second):
    rows = []
    for before, after in zip(first['examples'], second['examples'], strict=True):
        if before['id'] != after['id']:
            raise ValueError('Mesh comparisons must use identical reference ordering')
        rows.append(dict(id=after['id'], state=after['state'], truth_height_mm=after['truth_height_mm'],
                         materials=before['candidate'], floor_relative=after['candidate'],
                         gated=after['gated'], decision=after['decision']))
    return {name: app.lift_summary(rows, name) for name in ('materials', 'floor_relative', 'gated')} | {'examples': rows}


@torch.no_grad()
def assess(args):
    body, chair, upper, base, stats = lift.setup(args.project)
    models, validation = read_models(args)
    ref = args.study / 'references'
    rows = [r for r in pose_families(ref) if r['split'] == 'test']
    exposures = {style: app.package(args.study / 'captures' / style, rows, ref, 'views', 'holdout', body) for style in STYLES}
    original = exposures['standard'].cameras
    if any(not torch.equal(x.cameras, original) for x in exposures.values()):
        raise ValueError('Material groups changed frozen camera poses')
    train_rows = [r for r in pose_families(ref) if r['split'] == 'train']
    example = args.study / 'captures/standard/cases' / train_rows[0]['id'] / 'views/cameras.json'
    train_cameras = torch.stack([lift.camera_vector(c) for c in app.read(example) if c['split'] == 'train'])
    if (original[0, :, None] == train_cameras).all(-1).any():
        raise ValueError('Assessment cameras must differ from training cameras')
    sealed = {p.relative_to(args.project).as_posix(): lift.digest(p) for d in exposures.values() for p in d.files}
    lift.write_json(args.output / 'assessment_sha256.json', sealed)
    report = dict(validation=validation, preferred_on_validation=min(validation, key=validation.get), test={})
    for style, data in exposures.items():
        xy, certainty = lift.all_landmarks(upper, data.full)
        arm = base.evidence(xy, certainty, data.cameras)['features'].flatten(1)
        predictions = {tag: score_input(data, *model, arm, chair['floor_z']) for tag, model in models.items()}
        group = report['test'][style] = {'head': {k: p.summary for k, p in predictions.items()}}
        print(style, {k: v.summary for k, v in predictions.items()}, flush=True)
        if style in ('standard', 'both'):
            matched = app.mesh_scores(args, style, data, predictions['materials'], xy, certainty, body, chair, base, stats)
            floor = app.mesh_scores(args, style, data, predictions['floor_relative'], xy, certainty, body, chair, base, stats)
            group['mesh'] = merge_mesh_results(matched, floor)
            print(style, 'mesh', {k: v for k, v in group['mesh'].items() if k != 'examples'}, flush=True)
        lift.write_json(args.output / 'evaluation.json', report)


@torch.no_grad()
def oracle(args):
    """Isolate downstream error after the held-out models have been frozen and scored."""
    from floor_head import floor_agreement, sole_geometry

    baseline = app.read(args.output / 'evaluation.json')['test']
    sealed = app.read(args.output / 'assessment_sha256.json')
    if any(lift.digest(args.project / path) != stamp for path, stamp in sealed.items()):
        raise ValueError('Oracle diagnostic requires unchanged assessment inputs')
    body, chair, upper, base, _ = lift.setup(args.project)
    models, _ = read_models(args)
    _, head, prior, _ = models['floor_relative']
    reference = args.study / 'references'
    rows = [r for r in pose_families(reference) if r['split'] == 'test']
    report = {}
    for style in ('standard', 'both'):
        data = app.package(args.study / 'captures' / style, rows, reference, 'views', 'holdout', body)
        points = data.points.float()
        pixels, depth = lift.project_joints(points, data.crop_cameras)
        framed = (depth > .01) & ((pixels >= 0.) & (pixels < 1.)).all(-1)
        rotation = data.crop_cameras[..., :9].unflatten(-1, (3, 3))
        centers = -torch.einsum('bvji,bvj->bvi', rotation, data.crop_cameras[..., 9:12])[:, :, None]
        bounds = [(box['min'], box['max']) for box in chair['collision_boxes']]
        confidence = (framed & ~lift._box_occlusion(centers, points[:, None] - centers, bounds)).float()
        leg, _, ankle = lift.lower_geometry(pixels, confidence, data.crop_cameras, prior)
        xy, weight = lift.all_landmarks(upper, data.full)
        arm = base.evidence(xy, weight, data.cameras)['features'].flatten(1)
        logits, height = head(arm, leg, prior)
        state_height = lift.scored(logits, height, data.labels, data.heights)
        ground = data.labels == 0
        correct = logits.argmax(-1) == data.labels
        side_height = data.heights[torch.arange(len(rows)), (data.labels - 1).clamp_min(0)]
        low = (data.labels > 0) & (side_height < .020)
        floor = chair['floor_z']
        gate = floor_agreement(logits, height, leg, ankle, pixels, confidence, data.crop_cameras, prior, floor)
        target_logits = 8 * F.one_hot(data.labels, num_classes=3).float()
        ideal_gate = floor_agreement(target_logits, data.heights / lift.HEIGHT_SCALE, leg, ankle, pixels,
                                     confidence, data.crop_cameras, prior, floor)
        _, sole, valid = sole_geometry(leg, prior, floor)
        valid = valid.reshape(-1, 2, 2).all(-1)
        sole = sole.reshape(-1, 2, 2).amin(-1)
        error = ((sole - data.heights).abs()[valid] * 1000).mean().item()
        relation = {}
        raw, _ = lift.project_joints(points, data.cameras)
        pair_ground = {r['family']: i for i, r in enumerate(rows) if r['state'] == 'ground'}
        for i in torch.nonzero(low).flatten().tolist():
            image = args.study / 'captures' / style / 'cases' / rows[i]['id'] / 'views/cameras.json'
            records = sorted(app.read(image), key=lambda r: r['id'])
            size = torch.tensor([[r['width'], r['height']] for r in records])[:, None]
            side = int(data.labels[i]) - 1
            stations = slice(6 + side * 2, 8 + side * 2)
            shift = ((raw[i, :, stations] - raw[pair_ground[rows[i]['family']], :, stations]) * size).norm(dim=-1)
            relation[rows[i]['id']] = dict(lift_mm=1000 * side_height[i].item(),
                                           min_shift_px=shift.min().item(), max_shift_px=shift.max().item())
        report[style] = dict(predicted_points=baseline[style]['head']['floor_relative'],
                             true_projected_points={**state_height, 'ground_false_lifts': int((ground & ~correct).sum()),
                                                    'small_correct': int((low & correct).sum()), 'small_total': int(low.sum()),
                                                    'sole_height_mae_mm': error, 'accept_with_learned_head': int(gate.sum()),
                                                    'accept_with_true_labels': int(ideal_gate.sum()),
                                                    'small_accept_with_true_labels': int((low & ideal_gate).sum())},
                             paired_low_lift_pixel_shifts=relation)
        print(style, report[style]['true_projected_points'], flush=True)
    lift.write_json(args.output / 'oracle_low_lift.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'assess', 'oracle'))
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, default=STUDY / 'results')
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--locator-steps', type=int, default=900)
    parser.add_argument('--head-steps', type=int, default=450)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.project, args.study, args.output = [p.resolve() for p in (args.project, args.study, args.output)]
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.phase == 'train':
        if not args.mode or min(args.locator_steps, args.head_steps) <= 0:
            parser.error('Training requires a mode and positive step counts')
        train(args)
    elif args.phase == 'assess':
        assess(args)
    else:
        oracle(args)


if __name__ == '__main__':
    main()
