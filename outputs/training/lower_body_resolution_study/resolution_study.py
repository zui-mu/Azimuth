"""Paired native-resolution and ground evidence study for Azimuth."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch


STUDY = Path(__file__).resolve().parent
MATERIAL = STUDY.with_name('lower_body_material_contact_study')
APPEARANCE = STUDY.with_name('lower_body_appearance_study')
sys.path.insert(0, str(APPEARANCE))
import appearance_study as app
from appearance_study import lift

sys.path.insert(0, str(MATERIAL))
from floor_head import FloorHead, floor_agreement, sole_geometry

from azimuth.body import load_pose
from azimuth.collision import _body_regions


LEVELS = ('low', 'high')
STYLES = ('standard', 'varied')
LOWER_SIZE = (288, 216)
SEED = 20261119
INITIAL = MATERIAL / 'results/materials/weights.pt'


def paired_calibration(low, high):
    scale_x, rx = divmod(high['width'], low['width'])
    scale_y, ry = divmod(high['height'], low['height'])
    if (rx or ry or scale_x != scale_y or scale_x <= 1
            or any(low.get(key) != high.get(key) for key in ('id', 'split', 'R', 't', 'distortion'))
            or not np.allclose(np.diag([scale_x, scale_y, 1]) @ low['K'], high['K'], atol=1e-5, rtol=1e-6)):
        raise ValueError('Expected matched extrinsics and exactly scaled camera intrinsics')
    bounds = lift.crop_for_camera(low)
    return bounds, tuple(scale_x * n for n in bounds), lift.calibrated_crop(low, bounds)


def image(path, record):
    with Image.open(path / record['image']) as file:
        if file.size != (record['width'], record['height']):
            raise ValueError(f'Image and camera resolution disagree in {path}')
        return file.convert('RGB')


def capture(study, reference, rows, body, chair, level, split):
    expected_count = 5 if split == 'train' else 3
    cameras, cut_cameras, cut_sizes = [], [], []
    points, poses, translations, files = [], [], [], []
    full, lower = {s: [] for s in STYLES}, {s: [] for s in STYLES}
    regions = _body_regions(body.template)
    for row in rows:
        relative = Path('cases') / row['id'] / 'views'
        for style in STYLES:
            paths = {key: study / 'captures' / key / style / relative for key in LEVELS}
            records = {key: sorted(app.read(paths[key] / 'cameras.json'), key=lambda r: r['id']) for key in LEVELS}
            if any(len(ls) != expected_count or any(r['split'] != split for r in ls) for ls in records.values()):
                raise ValueError(f'Unexpected camera role or camera count for {row["id"]}/{style}')
            full_frames, lower_frames, camera, local, sizes = [], [], [], [], []
            for low, high in zip(records['low'], records['high'], strict=True):
                low_box, high_box, camera_local = paired_calibration(low, high)
                original = image(paths['low'], low)
                source, rect = (original, low_box) if level == 'low' else (image(paths['high'], high), high_box)
                tight = source.crop(rect).resize(LOWER_SIZE, Image.Resampling.LANCZOS)
                full_frames.append(lift.image_tensor(original))
                lower_frames.append(torch.from_numpy(np.array(tight).transpose(2, 0, 1).copy()))
                camera.append(lift.camera_vector(low))
                local.append(camera_local)
                sizes.append((low_box[2] - low_box[0], low_box[3] - low_box[1]))
                files.extend((paths['low'] / low['image'], paths[level] / (low if level == 'low' else high)['image']))
            files.extend(p / 'cameras.json' for p in paths.values())
            camera, local = torch.stack(camera), torch.stack(local)
            if style == STYLES[0]:
                cameras.append(camera)
                cut_cameras.append(local)
                cut_sizes.append(sizes)
            elif not (torch.equal(camera, cameras[-1]) and torch.equal(local, cut_cameras[-1])):
                raise ValueError('Paired frame appearance changed calibration')
            full[style].append(torch.stack(full_frames))
            lower[style].append(torch.stack(lower_frames))
        ref = reference / 'cases' / row['id'] / 'reference'
        q, t = load_pose(ref / 'pose.npz')
        poses.append(q)
        translations.append(t)
        points.append(app.points_from_mesh(ref / 'mesh.npz', regions))
        files.extend((ref / 'pose.npz', ref / 'mesh.npz'))
    cameras, cut_cameras = torch.stack(cameras), torch.stack(cut_cameras)
    points = torch.tensor(np.asarray(points), dtype=torch.float32)
    pixels, depth = lift.project_joints(points, cut_cameras)
    framed = (depth > .01) & ((pixels >= 0.) & (pixels < 1.)).all(-1)
    rotation = cut_cameras[..., :9].unflatten(-1, (3, 3))
    origin = -torch.einsum('bvji,bvj->bvi', rotation, cut_cameras[..., 9:12])[:, :, None]
    bounds = [(box['min'], box['max']) for box in chair['collision_boxes']]
    visible = framed & ~lift._box_occlusion(origin, points[:, None] - origin, bounds)
    heights = torch.tensor([[r['height_mm'][side] / 1000 for side in lift.SIDES] for r in rows])
    return SimpleNamespace(rows=rows, full={k: torch.stack(v) for k, v in full.items()},
                           lower={k: torch.stack(v) for k, v in lower.items()}, cameras=cameras,
                           crop_cameras=cut_cameras, sizes=torch.tensor(cut_sizes), points=points, pixels=pixels,
                           visible=visible, framed=framed, heights=heights,
                           labels=torch.tensor([lift.STATES.index(r['state']) for r in rows]),
                           q=torch.tensor(np.asarray(poses)), t=torch.tensor(np.asarray(translations)), files=files)


def signature(project, files):
    return {p.relative_to(project).as_posix(): lift.digest(p) for p in sorted(set(files))}


def initial(chair):
    match = app.read(INITIAL.with_name('training.json'))['weights_sha256']
    if lift.digest(INITIAL) != match:
        raise ValueError('Previous material checkpoint changed')
    state = torch.load(INITIAL, map_location='cpu', weights_only=True)
    if state['floor_z'] != chair['floor_z']:
        raise ValueError('Inconsistent ground plane')
    model, head = lift.lower_locator(), FloorHead(chair['floor_z'])
    model.load_state_dict(state['lower'])
    head.load_state_dict(state['heads']['floor_relative']['state'])
    return model, head


def balanced_styles(count, rng):
    return (torch.arange(count) % 2)[torch.randperm(count, generator=rng)]


def fit_locator(model, train, validation, steps, name):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005)
    frames = torch.stack([train.lower[style].flatten(0, 1) for style in STYLES])
    generator = torch.Generator().manual_seed(SEED)
    appearance_rng = torch.Generator().manual_seed(SEED + 1)
    best_score, saved, log = float('inf'), None, []
    for step in range(1, steps + 1):
        model.train()
        ix = torch.randint(frames.shape[1], (8,), generator=generator)
        style = balanced_styles(len(ix), appearance_rng)
        loss = app.loss_at(model, frames[style, ix], train, ix)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 75 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                metrics = {}
                for k, imgs in validation.lower.items():
                    flat = imgs.flatten(0, 1)
                    metrics[k] = torch.stack([app.loss_at(model, flat[i], validation, i)
                                              for i in torch.arange(len(flat)).split(8)]).mean().item()
            score = sum(metrics.values()) / len(metrics)
            log.append(dict(step=step, loss=loss.item(), validation=metrics, objective=score))
            print(name, 'locator', log[-1], flush=True)
            if score < best_score:
                best_score = score
                saved = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(saved)
    return model.eval(), log


@torch.no_grad()
def feature_batches(data, upper, locator, base, prior):
    views = torch.tensor(list(combinations(range(data.cameras.shape[1]), 3)))
    poses = torch.arange(len(data.rows)).repeat_interleave(len(views))
    views = views.repeat(len(data.rows), 1)
    row = poses[:, None]
    out = {}
    for style in STYLES:
        pixels, confidence = lift.all_landmarks(upper, data.full[style])
        xy, quality = lift.all_landmarks(locator, data.lower[style])
        cam = data.crop_cameras[row, views]
        xy, quality = xy[row, views], quality[row, views]
        arm = base.evidence(pixels[row, views], confidence[row, views], data.cameras[row, views])['features'].flatten(1)
        leg, ankles, valid = lift.lower_geometry(xy, quality, cam, prior)
        out[style] = SimpleNamespace(arm=arm, leg=leg, xy=xy, quality=quality, cam=cam, ankles=ankles, valid=valid,
                                     upper_xy=pixels, upper_conf=confidence, labels=data.labels[poses], heights=data.heights[poses])
    return out


def fit_head(head, train, val, prior, steps):
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0012, weight_decay=.005)
    arm = torch.stack([train[s].arm for s in STYLES])
    leg = torch.stack([train[s].leg for s in STYLES])
    labels, heights = train['standard'].labels, train['standard'].heights
    sample_rng = torch.Generator().manual_seed(SEED + 2)
    style_rng = torch.Generator().manual_seed(SEED + 3)
    best, selection, score = None, None, float('inf')
    for step in range(1, steps + 1):
        ix = torch.randint(len(labels), (32,), generator=sample_rng)
        style = balanced_styles(len(ix), style_rng)
        loss = head.training_loss(arm[style, ix], leg[style, ix], prior, labels[ix], heights[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                metrics = {k: lift.scored(*head(v.arm, v.leg, prior), v.labels, v.heights) for k, v in val.items()}
            value = app.objective(metrics)
            if value < score:
                best = {k: v.clone() for k, v in head.state_dict().items()}
                selection = dict(step=step, objective=value, metrics=metrics)
                score = value
    head.load_state_dict(best)
    return head.eval(), selection


def evidence(head, data, prior, floor_z):
    from resolution_gate import make_evidence

    logits, heights = head(data.arm, data.leg, prior)
    rays = make_evidence(logits, heights, data.leg, data.valid, data.xy, data.quality, data.cam, prior, floor_z)
    return logits, heights, rays


def train(args):
    from resolution_gate import calibrate_gate

    torch.manual_seed(SEED)
    out = args.output / args.level
    out.mkdir(parents=True, exist_ok=False)
    ref = MATERIAL / 'references'
    body, chair, upper, base, _ = lift.setup(args.project)
    samples = lift.examples(ref)
    train_data, val_data = [capture(args.study, ref, [r for r in samples if r['split'] == role], body,
                                    chair, args.level, 'train') for role in ('train', 'val')]
    manifest = signature(args.project, [*train_data.files, *val_data.files, ref / 'examples.json'])
    lift.write_json(out / 'development_sha256.json', manifest)
    prior = train_data.points[train_data.labels == 0].mean(0)
    locator, head = initial(chair)
    locator, history = fit_locator(locator, train_data, val_data, args.locator_steps, args.level)
    tr, val = (feature_batches(x, upper, locator, base, prior) for x in (train_data, val_data))
    head, selected = fit_head(head, tr, val, prior, args.head_steps)
    with torch.no_grad():
        rays = [evidence(head, val[style], prior, chair['floor_z'])[2] for style in STYLES]
        merged = {key: torch.cat([item[key] for item in rays]) for key in rays[0]}
        gate, gate_report = calibrate_gate(merged, torch.cat([val[k].labels for k in STYLES]))
    weight_path = out / 'weights.pt'
    torch.save(dict(locator=locator.state_dict(), head=head.state_dict(), prior=prior, floor_z=chair['floor_z']), weight_path)
    lift.write_json(out / 'training.json', dict(level=args.level, seed=SEED, locator_steps=args.locator_steps,
                    head_steps=args.head_steps, locator=history, selected=selected, gate=gate, gate_validation=gate_report,
                    weights_sha256=lift.digest(weight_path), development_sha256=lift.digest(out / 'development_sha256.json'),
                    initialization_sha256=lift.digest(INITIAL)))
    print(args.level, 'head', selected, 'gate', gate, 'gate_validation', gate_report, flush=True)


def load_model(args, level, chair):
    folder = args.output / level
    info = app.read(folder / 'training.json')
    weights, data = folder / 'weights.pt', folder / 'development_sha256.json'
    if (lift.digest(weights) != info['weights_sha256'] or lift.digest(data) != info['development_sha256']
            or any(lift.digest(args.project / name) != digest for name, digest in app.read(data).items())):
        raise ValueError(f'Changed model or development inputs: {level}')
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    if saved['floor_z'] != chair['floor_z']:
        raise ValueError('Ground coordinate changed after training')
    locator, head = lift.lower_locator().eval(), FloorHead(saved['floor_z']).eval()
    locator.load_state_dict(saved['locator'])
    head.load_state_dict(saved['head'])
    return locator, head, saved['prior'], info['gate']


def heldout_rows(reference):
    rows = app.read(reference / 'examples.json')['examples']
    families = {r['family'] for r in rows}
    if len(rows) != 24 or len(families) != 8 or any(r['split'] != 'test' for r in rows):
        raise ValueError('Expected eight new test-only families')
    for family in families:
        items = [r['state'] for r in rows if r['family'] == family]
        if len(items) != 3 or set(items) != set(lift.STATES):
            raise ValueError(f'Invalid state matching in {family}')
    return rows


@torch.no_grad()
def assess(args):
    from resolution_gate import apply_gate, summarize_gate

    body, chair, upper, base, stats = lift.setup(args.project)
    reference = args.study / 'references'
    rows = heldout_rows(reference)
    previous = lift.examples(MATERIAL / 'references')
    if {r['id'] for r in rows} & {r['id'] for r in previous}:
        raise ValueError('Reused prior posture ID in fresh test')
    first = next(r for r in previous if r['split'] == 'train')
    camera_file = args.study / 'captures/low/standard/cases' / first['id'] / 'views/cameras.json'
    dev_cameras = torch.stack([lift.camera_vector(c) for c in app.read(camera_file)])
    models = {level: load_model(args, level, chair) for level in LEVELS}
    inputs = {level: capture(args.study, reference, rows, body, chair, level, 'holdout') for level in LEVELS}
    if not torch.equal(inputs['low'].cameras, inputs['high'].cameras):
        raise ValueError('Resolution variants must share spatial camera coordinates')
    if (inputs['low'].cameras[0, :, None] == dev_cameras).all(-1).any():
        raise ValueError('Final assessment reused a training camera')
    files = [p for data in inputs.values() for p in data.files]
    lift.write_json(args.output / 'assessment_sha256.json', signature(args.project, [*files, reference / 'examples.json']))
    result = {}
    for level in LEVELS:
        locator, head, prior, params = models[level]
        data = inputs[level]
        pairs = feature_batches(data, upper, locator, base, prior)
        result[level] = {}
        for style, pair in pairs.items():
            logits, height, rays = evidence(head, pair, prior, chair['floor_z'])
            ready = apply_gate(rays, params)
            strict = floor_agreement(logits, height, pair.leg, pair.valid, pair.xy, pair.quality, pair.cam,
                                     prior, chair['floor_z'])
            decision = logits.argmax(1)
            true_height = data.heights[torch.arange(len(rows)), (data.labels - 1).clamp_min(0)]
            low = (data.labels > 0) & (true_height < .020)
            low_correct = low & (decision == data.labels)
            error2d = ((pair.xy - data.pixels) * data.sizes[:, :, None]).norm(dim=-1)
            _, soles, valid = sole_geometry(pair.leg, prior, chair['floor_z'])
            valid = valid.reshape(-1, 2, 2).all(-1)
            soles = soles.reshape(-1, 2, 2).amin(-1)
            error3d = (soles - data.heights).abs()[valid] * 1000
            report = lift.scored(logits, height, data.labels, data.heights)
            report.update({'common_pixel_error': error2d[data.framed].mean().item(),
                           'raw_sole_height_mae_mm': error3d.mean().item() if len(error3d) else None,
                           'reconstructed_sole_count': int(valid.sum()), 'small_lift_correct': int(low_correct.sum()),
                           'small_lift_count': int(low.sum()), 'small_lift_accepted_correct': int((low_correct & ready).sum())})
            print(level, style, 'classification', report, flush=True)
            scores = SimpleNamespace(logits=logits, height=height, ankle=pair.ankles, ankle_valid=pair.valid, use=ready)
            mesh = app.mesh_scores(args, style, data, scores, pair.upper_xy, pair.upper_conf, body, chair, base, stats)
            result[level][style] = dict(head=report, gate=summarize_gate(rays, data.labels, ready),
                                        strict_gate=summarize_gate(rays, data.labels, strict), mesh=mesh)
            print(level, style, 'mesh', {k: v for k, v in mesh.items() if k != 'examples'}, flush=True)
            lift.write_json(args.output / 'evaluation.json', result)


@torch.no_grad()
def diagnose(args):
    """Use truth projections after evaluation to distinguish evidence from head errors."""
    from resolution_gate import apply_gate, make_evidence, summarize_gate

    sealed = app.read(args.output / 'assessment_sha256.json')
    if any(lift.digest(args.project / file) != stamp for file, stamp in sealed.items()):
        raise ValueError('Diagnostic requires unchanged assessment geometry and inputs')
    result = {}
    body, chair, upper, base, _ = lift.setup(args.project)
    reference = args.study / 'references'
    rows = heldout_rows(reference)
    floor = chair['floor_z']
    for level in LEVELS:
        locator, head, prior, params = load_model(args, level, chair)
        data = capture(args.study, reference, rows, body, chair, level, 'holdout')
        styles = {}
        for style, pair in feature_batches(data, upper, locator, base, prior).items():
            _, _, actual = evidence(head, pair, prior, floor)
            projected = data.pixels
            visible = data.visible.float()
            lower, _, ankle_valid = lift.lower_geometry(projected, visible, data.crop_cameras, prior)
            logits, height = head(pair.arm, lower, prior)
            truth = make_evidence(logits, height, lower, ankle_valid, projected, visible,
                                  data.crop_cameras, prior, floor)
            ideal_logits = torch.nn.functional.one_hot(data.labels, num_classes=3).float() * 8
            ideal = make_evidence(ideal_logits, data.heights / lift.HEIGHT_SCALE, lower, ankle_valid, projected,
                                  visible, data.crop_cameras, prior, floor)
            actual_reliable = actual['pair_error_mm'] <= params['max_pair_error_mm']
            truth_reliable = truth['pair_error_mm'] <= params['max_pair_error_mm']
            small = ((data.labels > 0) & (data.heights.amax(1) < .020))
            styles[style] = dict(
                actual=summarize_gate(actual, data.labels, apply_gate(actual, params)),
                truth_2d=summarize_gate(truth, data.labels, apply_gate(truth, params)),
                ideal=summarize_gate(ideal, data.labels, apply_gate(ideal, params)),
                current_truth_2d_state_correct=int((logits.argmax(1) == data.labels).sum()),
                current_truth_2d_small_correct=int(((logits.argmax(1) == data.labels) & small).sum()),
                actual_resolved_stations=int(actual_reliable.sum()),
                truth_2d_resolved_stations=int(truth_reliable.sum()),
                total_stations=actual_reliable.numel(),
                cases_with_both_feet_supported=int(actual_reliable.any(-1).all(-1).sum()),
            )
            print(level, style, styles[style], flush=True)
        result[level] = styles
    lift.write_json(args.output / 'evidence_diagnostic.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'assess', 'diagnose'))
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, default=STUDY / 'results')
    parser.add_argument('--level', choices=LEVELS)
    parser.add_argument('--locator-steps', type=int, default=675)
    parser.add_argument('--head-steps', type=int, default=350)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.project, args.study, args.output = (p.resolve() for p in (args.project, args.study, args.output))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.phase == 'train':
        if not args.level or min(args.locator_steps, args.head_steps) < 1:
            parser.error('Training requires a level and positive step counts')
        train(args)
    elif args.phase == 'assess':
        assess(args)
    else:
        diagnose(args)


if __name__ == '__main__':
    main()
