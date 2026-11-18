"""Train and evaluate paired appearance variants of the Azimuth lower-body model."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
import torch.nn.functional as F


STUDY = Path(__file__).resolve().parent
PREVIOUS = STUDY.with_name('lower_body_lift_study')
sys.path.insert(0, str(PREVIOUS))
import lift_study as lift

from azimuth.body import load_pose
from azimuth.collision import _body_regions
from lift_mesh import LiftMeshRefiner


MODES = ('single', 'color', 'mixed')
SEED = 20261117
COLORS = ('workbench', 'eevee')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def choose_images(first, second, use_second):
    return torch.where(use_second[:, None, None, None], second, first)


def augment_colors(images, generator):
    """Perturb pixel colors only. Camera intrinsics and labels remain valid."""
    leading = images.shape[:-3]
    rgb = images.reshape(-1, *images.shape[-3:]).float() / 255.
    count = len(rgb)
    def uniform(channels, lower, upper):
        return torch.empty(count, channels, 1, 1).uniform_(lower, upper, generator=generator)

    saturation = uniform(1, .35, 1.45)
    gray = (rgb * rgb.new_tensor([.2126, .7152, .0722])[None, :, None, None]).sum(1, keepdim=True)
    rgb = gray + saturation * (rgb - gray)
    rgb = ((rgb - .5) * uniform(1, .65, 1.50) + .5) * uniform(1, .7, 1.55) + uniform(1, -.15, .28)
    rgb = rgb.clamp(0, 1).pow(uniform(1, .65, 1.45)) * uniform(3, .85, 1.15)
    return rgb.clamp(0, 1).mul(255).round().to(torch.uint8).reshape(*leading, *images.shape[-3:])


def style_mask(count, generator):
    use_second = torch.zeros(count, dtype=torch.bool)
    use_second[torch.randperm(count, generator=generator)[:count // 2]] = True
    return use_second


def paired_capture(reference, original, paired_root):
    frames = []
    for row in original.rows:
        rel = Path('cases') / row['id'] / 'views'
        clean = sorted((c for c in read(reference / rel / 'cameras.json') if c['split'] == 'train'), key=lambda x: x['id'])
        paired = sorted((c for c in read(paired_root / rel / 'cameras.json') if c['split'] == 'train'), key=lambda x: x['id'])
        calibration = ('id', 'K', 'R', 't', 'width', 'height', 'distortion', 'split')
        matrix = lambda records: [tuple(c.get(name) for name in calibration) for c in records]
        if len(clean) != len(original.names) or matrix(clean) != matrix(paired):
            raise ValueError(f'Mismatched paired cameras for {row["id"]}')
        frames.append(lift.observations(paired_root / rel, paired)[:2])
    full, lower = [torch.stack(parts) for parts in zip(*frames)]
    return SimpleNamespace(**(vars(original) | {'full': full, 'lower': lower}))


def color_capture(original):
    # A fixed second pass through differently lit-looking frames for the pose head.
    seed = SEED + 22
    return SimpleNamespace(**(vars(original) | {
        'full': augment_colors(original.full, torch.Generator().manual_seed(seed)),
        'lower': augment_colors(original.lower, torch.Generator().manual_seed(seed)),
    }))


def loss_at(model, rgb, labels, ids):
    target = labels.pixels.flatten(0, 1)[ids]
    visible = labels.visible.flatten(0, 1)[ids]
    framed = labels.framed.flatten(0, 1)[ids]
    heatmap, confidence = lift.loss_components(*model(lift.normalize(rgb)), target, visible, framed)
    return heatmap + .20 * confidence


def locator_fit(mode, upper, wb_train, ee_train, validation, steps):
    torch.manual_seed(SEED)
    net = lift.lower_locator(upper)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    images = wb_train.lower.flatten(0, 1)
    paired = ee_train.lower.flatten(0, 1)
    sample_rng = torch.Generator().manual_seed(SEED)
    style_rng = torch.Generator().manual_seed(SEED + 1)
    rgb_rng = torch.Generator().manual_seed(SEED + 2)
    best, best_loss, log = None, float('inf'), []
    for step in range(1, steps + 1):
        net.train()
        ids = torch.randint(len(images), (12,), generator=sample_rng)
        rgb = images[ids]
        second = style_mask(len(ids), style_rng)
        if mode == 'color':
            rgb = choose_images(rgb, augment_colors(rgb, rgb_rng), second)
        elif mode == 'mixed':
            rgb = choose_images(rgb, paired[ids], second)
        loss = loss_at(net, rgb, wb_train, ids)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 75 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                metrics = {}
                for name, val in validation.items():
                    flat = val.lower.flatten(0, 1)
                    losses = [loss_at(net, flat[i], val, i) for i in torch.arange(len(flat)).split(12)]
                    metrics[name] = torch.stack(losses).mean().item()
            score = sum(metrics.values()) / len(metrics)
            log.append(dict(step=step, train_loss=loss.item(), validation=metrics, selection_loss=score))
            print(mode, 'locator', log[-1], flush=True)
            if score < best_loss:
                best_loss = score
                best = {name: value.clone() for name, value in net.state_dict().items()}
    net.load_state_dict(best)
    return net.eval(), log


@torch.no_grad()
def head_inputs(capture, upper, lower, base, prior):
    arm, leg, *_, ids, _, _ = lift.features(capture, upper, lower, base, prior)
    return torch.cat((arm, leg), dim=1), capture.labels[ids], capture.heights[ids]


def objective(scores):
    value = []
    for report in scores.values():
        ground = report['confusion_true_by_predicted'][0]
        false_lift = (ground[1] + ground[2]) / max(sum(ground), 1)
        value.append(report['raised_height_mae_mm'] + 25. * (1. - report['state_accuracy']) + 10. * false_lift)
    return sum(value) / len(value)


def head_fit(first, second, labels, heights, validation, steps):
    torch.manual_seed(SEED)
    model = lift.LiftHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    sample_rng = torch.Generator().manual_seed(SEED + 3)
    style_rng = torch.Generator().manual_seed(SEED + 4)
    best, selection, score = None, None, float('inf')
    def head(features):
        return model(features[:, :48], features[:, 48:])

    for step in range(1, steps + 1):
        ids = torch.randint(len(first), (48,), generator=sample_rng)
        on_second = style_mask(len(ids), style_rng)
        features = torch.where(on_second[:, None], second[ids], first[ids])
        logits, estimate = head(features)
        loss = F.cross_entropy(logits, labels[ids]) + 4 * F.smooth_l1_loss(estimate, heights[ids] / lift.HEIGHT_SCALE)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                metrics = {name: lift.scored(*head(x), state, target) for name, (x, state, target) in validation.items()}
            candidate = objective(metrics)
            if candidate < score:
                best = {name: value.clone() for name, value in model.state_dict().items()}
                selection = {'step': step, 'objective': candidate, 'metrics': metrics}
                score = candidate
    return best, selection


def train(args):
    result = args.output / args.mode
    result.mkdir(parents=True, exist_ok=False)
    body, chair, upper, base, _ = lift.setup(args.project)
    ref = PREVIOUS / 'dataset'
    pairing = args.study / 'captures/eevee'
    wb_train = lift.Capture(ref, 'train', 'train', body, chair)
    wb_val = lift.Capture(ref, 'val', 'train', body, chair)
    ee_train, ee_val = (paired_capture(ref, base_capture, pairing) for base_capture in (wb_train, wb_val))
    validation = dict(workbench=wb_val, eevee=ee_val)
    prior = wb_train.points[wb_train.labels == 0].mean(0)
    lower, history = locator_fit(args.mode, upper, wb_train, ee_train, validation, args.locator_steps)
    first, labels, heights = head_inputs(wb_train, upper, lower, base, prior)
    alternate = {'single': wb_train, 'mixed': ee_train}.get(args.mode)
    second = first if alternate is wb_train else head_inputs(
        alternate if alternate is not None else color_capture(wb_train), upper, lower, base, prior)[0]
    val = {name: head_inputs(cap, upper, lower, base, prior) for name, cap in validation.items()}
    head, selection = head_fit(first, second, labels, heights, val, args.head_steps)
    torch.save({'lower_locator': lower.state_dict(), 'head': head, 'prior': prior}, result / 'weights.pt')
    lift.write_json(result / 'training.json', {'mode': args.mode, 'seed': SEED,
                     'locator_steps': args.locator_steps, 'head_steps': args.head_steps,
                     'training_base_images': int(wb_train.lower.shape[0] * wb_train.lower.shape[1]),
                     'training_base_triples': len(labels), 'locator': history, 'selection': selection,
                     'paired_capture_manifest_sha256': lift.digest(pairing / 'render_report.json'),
                     'reference_seal_sha256': lift.digest(PREVIOUS / 'results/dataset_sha256.json'),
                     'weights_sha256': lift.digest(result / 'weights.pt')})
    print(args.mode, 'validation', selection, flush=True)


def read_candidate(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    lower = lift.lower_locator().eval()
    head = lift.LiftHead().eval()
    lower.load_state_dict(saved['lower_locator'])
    head.load_state_dict(saved['head'])
    return lower, head, saved['prior']


def points_from_mesh(path, regions):
    with np.load(path) as mesh:
        vertices = mesh['vertices']
        sole = [vertices[regions[side][region]] for side in lift.SIDES for region in ('heel', 'forefoot')]
        stations = [v[np.argsort(v[:, 2])[:6]].mean(0) for v in sole]
        return np.concatenate((mesh['joints_m'][list(lift.JOINTS)], stations))


def package(root, rows, ref_root, view_name, view_split, body):
    full, lower, cams, crop_cams, targets, poses, translations, widths, paths = [], [], [], [], [], [], [], [], []
    regions = _body_regions(body.template)
    for row in rows:
        path = root / 'cases' / row['id'] / view_name
        records = read(path / 'cameras.json')
        if view_split:
            records = [r for r in records if r['split'] == view_split]
        records.sort(key=lambda c: c['id'])
        if len(records) != 3:
            raise ValueError(f'Expected exactly 3 views in {path}')
        a, b, c, d = lift.observations(path, records)
        for data, item in zip((full, lower, cams, crop_cams), (a, b, c, d)):
            data.append(item)
        ref = ref_root / 'cases' / row['id'] / 'reference'
        q, t = load_pose(ref / 'pose.npz')
        poses.append(q)
        translations.append(t)
        targets.append(points_from_mesh(ref / 'mesh.npz', regions))
        xyxy = [lift.crop_for_camera(r) for r in records]
        widths.append([(r - l, b - t) for l, t, r, b in xyxy])
        paths.extend((path / 'cameras.json', ref / 'pose.npz', ref / 'mesh.npz', *(path / r['image'] for r in records)))
    return SimpleNamespace(rows=rows, full=torch.stack(full), lower=torch.stack(lower), cameras=torch.stack(cams),
                           crop_cameras=torch.stack(crop_cams), points=torch.tensor(np.asarray(targets)),
                           q=torch.tensor(np.asarray(poses)), t=torch.tensor(np.asarray(translations)),
                           sizes=torch.tensor(widths), labels=torch.tensor([lift.STATES.index(r['state']) for r in rows]),
                           heights=torch.tensor([[r['height_mm'][side] / 1000. for side in lift.SIDES] for r in rows]),
                           files=paths)


def evidence_decision(logits, prediction, features, valid_ankle, xy, confidence, cameras, prior):
    """Allow a mesh lift only when ankles and soles agree across cameras."""
    joints = features.reshape(-1, lift.POINTS, 4)
    points = prior + joints[..., :3] * .10
    projection, _ = lift.project_joints(points, cameras)
    support = (confidence >= .20) & ((projection - xy).norm(dim=-1) < .022)
    reliable_sole = (support[:, :, 6:].sum(1) >= 2) & joints[:, 6:, 3].bool() & (joints[:, 6:, :3].abs() < 3.).all(-1)
    side_evidence = valid_ankle & reliable_sole.reshape(-1, 2, 2).any(-1)
    state = logits.argmax(dim=1)
    probability = logits.softmax(dim=1).amax(dim=1)
    available = side_evidence.all(1)
    raised = state > 0
    side = (state - 1).clamp_min(0)
    estimated = prediction[torch.arange(len(state)), side] * lift.HEIGHT_SCALE
    available &= (probability >= .50) & (~raised | (estimated > .005))
    return available


@torch.no_grad()
def score_model(data, lower, head, prior, arm_features):
    xy, confidence = lift.all_landmarks(lower, data.lower)
    features, ankles, ankle_valid = lift.lower_geometry(xy, confidence, data.crop_cameras, prior)
    logits, height = head(arm_features, features)
    pixels, depths = lift.project_joints(data.points.to(data.crop_cameras.dtype), data.crop_cameras)
    framed = ((pixels >= 0.) & (pixels < 1.)).all(-1) & (depths > .01)
    error = ((pixels - xy) * data.sizes[:, :, None]).norm(dim=-1)
    use = evidence_decision(logits, height, features, ankle_valid, xy, confidence, data.crop_cameras, prior)
    summary = lift.scored(logits, height, data.labels, data.heights)
    side = (data.labels - 1).clamp_min(0)
    by_row = torch.arange(len(side))
    true_height = data.heights[by_row, side]
    small = (data.labels > 0) & (true_height < .020)
    correct = logits.argmax(1) == data.labels
    ground = data.labels == 0
    summary.update(keypoint_error_px=error[framed].mean().item(), ankle_valid=int(ankle_valid.sum()),
                   ankle_total=ankle_valid.numel(), evidence_accepted=int(use.sum()),
                   correct_with_evidence=int((correct & use).sum()),
                   false_lift_ground_cases=int((~correct & ground).sum()), ground_cases=int(ground.sum()),
                   small_lift_cases=int(small.sum()), small_lift_state_correct=int((small & correct).sum()))
    return SimpleNamespace(logits=logits, height=height, ankle=ankles, ankle_valid=ankle_valid, use=use, summary=summary)


def lift_summary(rows, model):
    summary = lift.mesh_totals(rows, model)
    confirmed = [r for r in rows if r.get('decision') != 'unknown']
    summary['confirmed_cases'] = len(confirmed) if model == 'gated' else len(rows)
    summary['unconfirmed_cases'] = len(rows) - summary['confirmed_cases']
    if model == 'gated':
        summary['correct_raised_with_evidence'] = sum(
            (r['state'] != 'ground' and r['decision'] != 'unknown'
             and r[model]['height_mm'][lift.STATES.index(r['state'])-1] > 5
             and r[model]['height_mm'][2-lift.STATES.index(r['state'])] <= 5) for r in rows)
    return summary


@torch.no_grad()
def mesh_scores(args, name, data, scores, xy, certainty, body, chair, base, stats):
    solver = LiftMeshRefiner(args.project, body=body, chair=chair)
    raw_q, raw_t = lift.decode(base(xy, certainty, data.cameras), stats)
    baseline = lift.previous_contact(args.project, body, chair, base, stats)
    baseline_q, baseline_t = lift.decode(baseline(xy, certainty, data.cameras), stats)
    rows = []
    for i, reference in enumerate(data.rows):
        q, t, diagnostics = lift.into_mesh(solver, raw_q[i], raw_t[i], scores.logits[i], scores.height[i],
                                           scores.ankle[i], scores.ankle_valid[i])
        refs = (data.q[i], data.t[i])
        previous = lift.summarize_mesh(body, chair, baseline_q[i], baseline_t[i], *refs)
        candidate = lift.summarize_mesh(body, chair, q, t, *refs)
        accepted = bool(scores.use[i] and diagnostics['collision_free'] and diagnostics['seat_supported'])
        state = lift.STATES[scores.logits[i].argmax().item()]
        rows.append({'id': reference['id'], 'state': reference['state'], 'truth_height_mm': (data.heights[i]*1000).tolist(),
                     'classifier': state, 'decision': state if accepted else 'unknown', 'previous': previous,
                     'candidate': candidate, 'gated': candidate if accepted else previous})
    return {'examples': rows, **{model: lift_summary(rows, model) for model in ('previous', 'candidate', 'gated')}}


@torch.no_grad()
def assess(args):
    body, chair, upper, base, stats = lift.setup(args.project)
    training = {mode: read(args.output / mode / 'training.json') for mode in MODES}
    selected = min(training, key=lambda it: training[it]['selection']['objective'])
    models = {}
    for mode in MODES:
        path = args.output / mode / 'weights.pt'
        if training[mode]['weights_sha256'] != lift.digest(path):
            raise ValueError(f'Changed checkpoint for {mode}')
        models[mode] = read_candidate(path)
    old, lower, heads = lift.read_models(SimpleNamespace(project=args.project, output=PREVIOUS / 'results'))
    models['prior_pilot'] = lower, heads['arm_and_leg'], old['prior']
    fresh_ref = args.study / 'new_reference'
    rows = read(fresh_ref / 'examples.json')['examples']
    if len(rows) != 24 or len({r['family'] for r in rows}) != 8 or any(r['split'] != 'test' for r in rows):
        raise ValueError('Expected 24 held-out poses across eight fresh families')
    historical = PREVIOUS / 'dataset'
    known = [r for r in lift.examples(historical) if r['split'] == 'test']
    old_ref = args.project / lift.BLIND
    previous = []
    for record in read(old_ref / 'sealed_manifest.json')['poses']:
        case = old_ref / 'cases' / record['id'] / 'reference/quality.json'
        for rel, sha in record['input_hashes'].items():
            if lift.digest(old_ref / rel) != sha:
                raise ValueError(f'Old sealed case changed: {rel}')
        quality = read(case)['geometry']
        heights = {side: min(quality['feet_gap_mm'][side].values()) for side in lift.SIDES}
        side = max(heights, key=heights.get)
        previous.append(dict(id=record['id'], state=side if heights[side] > 5. else 'ground', height_mm=heights))
    configs = (
        ('paired_workbench', historical, known, historical, 'views', 'holdout'),
        ('paired_eevee', PREVIOUS / 'render_shift', known, historical, 'views', 'holdout'),
        ('sealed_full', old_ref, previous, old_ref, 'full', None),
        ('sealed_crop', old_ref, previous, old_ref, 'crop', None),
        ('fresh_workbench', args.study / 'captures/fresh_workbench', rows, fresh_ref, 'views', 'holdout'),
        ('fresh_eevee', args.study / 'captures/fresh_eevee', rows, fresh_ref, 'views', 'holdout'),
    )
    data = {name: package(root, inputs, reference, view, split, body)
            for name, root, inputs, reference, view, split in configs}
    if not torch.equal(data['fresh_workbench'].cameras, data['fresh_eevee'].cameras):
        raise ValueError('Fresh test appearances must be camera matched')
    validation_camera = read(PREVIOUS / 'dataset/capture_plan.json')['camera_records']
    old_matrices = torch.stack([lift.camera_vector(c) for c in validation_camera])
    if (data['fresh_workbench'].cameras[0, :, None] == old_matrices).all(-1).any():
        raise ValueError('A fresh camera duplicates a prior camera')
    sealed = {path.relative_to(args.project).as_posix(): lift.digest(path)
              for group in data.values() for path in group.files}
    lift.write_json(args.output / 'assessment_sha256.json', sealed)
    result = {'selected_from_validation': selected, 'test': {}}
    for name, inputs in data.items():
        xy, certainty = lift.all_landmarks(upper, inputs.full)
        arm = base.evidence(xy, certainty, inputs.cameras)['features'].flatten(1)
        scores = {tag: score_model(inputs, *model, arm) for tag, model in models.items()}
        result['test'][name] = {'head': {tag: item.summary for tag, item in scores.items()}}
        print(name, {tag: [v.summary['state_correct'], round(v.summary['raised_height_mae_mm'], 2),
                          v.summary['evidence_accepted']] for tag, v in scores.items()}, flush=True)
        if name.startswith('fresh_'):
            mesh = mesh_scores(args, name, inputs, scores[selected], xy, certainty, body, chair, base, stats)
            result['test'][name]['mesh'] = mesh
            print(name, 'mesh', {tag: value for tag, value in mesh.items() if tag != 'examples'}, flush=True)
        lift.write_json(args.output / 'evaluation.json', result)


@torch.no_grad()
def diagnose(args):
    """Compare single-factor render changes with the already selected weights."""
    body, _, upper, base, _ = lift.setup(args.project)
    evaluation = read(args.output / 'evaluation.json')
    mode = evaluation['selected_from_validation']
    weights = args.output / mode / 'weights.pt'
    sha = lift.digest(weights)
    if sha != read(weights.with_name('training.json'))['weights_sha256']:
        raise ValueError('Diagnostic requires the frozen assessed checkpoint')
    candidate = read_candidate(weights)
    reference = args.study / 'new_reference'
    rows = read(reference / 'examples.json')['examples']
    names = ('fresh_eevee_standard', 'fresh_eevee_material_only', 'fresh_eevee_light_only', 'fresh_eevee')
    inputs = {}
    for name in names:
        capture = args.study / 'captures' / name
        if (capture / 'render_report.json').is_file():
            inputs[name] = package(capture, rows, reference, 'views', 'holdout', body)
    if not {'fresh_eevee_standard', 'fresh_eevee'}.issubset(inputs):
        raise ValueError('The standard and changed Eevee render pairs are required')
    report = {'checkpoint_sha256': sha, 'model': mode, 'conditions': {}}
    standard = inputs['fresh_eevee_standard']
    for name, data in inputs.items():
        if not torch.equal(data.cameras, standard.cameras):
            raise ValueError(f'Scene and camera must match the standard pair: {name}')
        xy, certainty = lift.all_landmarks(upper, data.full)
        arm = base.evidence(xy, certainty, data.cameras)['features'].flatten(1)
        result = score_model(data, *candidate, arm)
        report['conditions'][name] = result.summary
        print(name, result.summary, flush=True)
    lift.write_json(args.output / 'appearance_diagnostic.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'assess', 'diagnose'))
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path, default=STUDY / 'results')
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--locator-steps', type=int, default=900)
    parser.add_argument('--head-steps', type=int, default=450)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.project, args.study, args.output = (p.resolve() for p in (args.project, args.study, args.output))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.phase == 'train':
        if not args.mode or min(args.locator_steps, args.head_steps) < 1:
            parser.error('Training requires a mode and positive step counts')
        train(args)
    elif args.phase == 'assess':
        assess(args)
    else:
        diagnose(args)


if __name__ == '__main__':
    main()
