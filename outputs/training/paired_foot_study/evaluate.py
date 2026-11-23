"""Select contact policy on development cases and assess the four frozen combinations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from time import perf_counter

import numpy as np
import torch

from data import HERE, STYLES, digest, feet, historical, loaded_inputs, read, reference, validate, verify_crops, write
from evaluate_feet import estimate_post
from solve import HEIGHT_WEIGHTS, MARGINS, PROBABILITY_WEIGHTS, baseline_fit, hypotheses, select
from train import RESULTS, load_new, rank

ARMS = ('current', 'training_only', 'solver_only', 'both')
PRIMARY = dict(margin=0., height_weight=.1, probability_weight=.5)
POLICIES = [PRIMARY, *(dict(margin=m, height_weight=h, probability_weight=p)
                      for m, h, p in product(MARGINS[1:], HEIGHT_WEIGHTS, PROBABILITY_WEIGHTS))]


def initialize():
    global runtime, body, normal, heads
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    heads = (feet.load_head('low'), load_new(read(RESULTS / 'selection.json')['selected']))


@torch.no_grad()
def network(net, sample):
    logits, raw = net(sample['low'][None], sample['camera'][None], sample['prior'][None])
    return logits[0], raw[0]


def row_metrics(sample, joints, cameras, proposal):
    check = proposal.checks
    result = estimate_post(runtime, proposal.pose, proposal.translation, sample, joints, cameras, check)
    geometry = check['final']
    return dict(**result, used=check.get('used'), chosen_state=check.get('chosen_state'),
                seat_gap_mm=feet.previous.seat_gap(geometry),
                floor_penetration_mm=geometry['ground_penetration_mm'],
                furniture_penetration_mm=geometry['maximum_sampled_penetration_mm'],
                intersecting_triangles=sum(geometry['intersecting_triangles_by_component'].values()))


def evaluate_row(task):
    row, asset, phase, policy = task
    with np.load(reference(row) / 'mesh.npz') as source:
        joints = torch.tensor(source['joints_m'])
    examples = []
    for look in STYLES:
        sample, = loaded_inputs(runtime, body, normal, row, look, asset, ((0, 1, 2),))
        cameras = torch.stack([feet.base.shared.lift.camera_vector(x) for x in sample['records']])
        result = dict(id=row['id'], family=row['family'], furniture=asset['id'], kind=asset['kind'], style=look,
                      band=row['band'], action=row['action'], ground_truth_mm=sample['target'].tolist())
        if phase == 'val':
            logit, raw = network(heads[1], sample)
            old = baseline_fit(runtime, sample, logit, raw)
            margin, proposals, traces = hypotheses(runtime, sample, logit, raw, max(MARGINS))
            result['policies'] = [row_metrics(sample, joints, cameras, select(old, margin, proposals, traces, rule))
                                  for rule in POLICIES]
        else:
            result['crop_checks'] = verify_crops([sample], runtime)
            for index, net in enumerate(heads):
                logit, raw = network(net, sample)
                old = baseline_fit(runtime, sample, logit, raw)
                margin, proposals, traces = hypotheses(runtime, sample, logit, raw, policy['margin'])
                new = select(old, margin, proposals, traces, policy)
                result[ARMS[index]] = row_metrics(sample, joints, cameras, old)
                result[ARMS[index + 2]] = row_metrics(sample, joints, cameras, new)
                result[f'head_{index}'] = dict(
                    probability=logit.softmax(-1).tolist(), raw_mm=raw.tolist(),
                    clamped_mm=feet.planted_heights(logit[None], raw[None])[0].tolist(),
                    margin=margin, candidates=traces)
        examples.append(result)
    return examples


def summarize(rows, values=None):
    truth = torch.tensor([r['ground_truth_mm'] for r in rows])
    estimate = torch.tensor([v['feet'] for v in values])
    stats = historical.metrics(estimate, truth)
    metrics = {name: (int(((estimate > 8.) & mask).sum()), int(mask.sum()))
               for name, mask in (
                   ('8_to_14', (truth > 8.) & (truth <= 14.)),
                   ('14_to_20', (truth > 14.) & (truth <= 20.)),
                   ('over_20', truth > 20.),
                   ('ground_false_raise', truth <= 8.))}
    stats.update(counts=metrics, cases=len(rows), physical=sum(x['supported'] for x in values),
                 collision=sum(x['collision_free'] for x in values),
                 body_mm=float(np.mean([x['body_mm'] for x in values])),
                 projection_px_at_256=float(np.mean([x['projection_px_at_256'] for x in values])),
                 max_floor_penetration_mm=max(x['floor_penetration_mm'] for x in values),
                 max_furniture_penetration_mm=max(x['furniture_penetration_mm'] for x in values),
                 max_seat_gap_mm=max((x['seat_gap_mm'] for x in values if x['seat_gap_mm'] is not None), default=None),
                 unresolved=sum(x['used']=='unresolved' for x in values),
                 routes=dict(Counter(x['used'] for x in values)))
    return stats


def bootstrap(rows, mode):
    groups = sorted({r['family'] for r in rows})
    scores = []
    for group in groups:
        family = [r for r in rows if r['family'] == group]
        truth = np.array([r['ground_truth_mm'] for r in family])
        baseline = np.array([r['current']['feet'] for r in family])
        estimate = np.array([r[mode]['feet'] for r in family])
        small = (truth > 8.) & (truth <= 20.)
        change_small = np.mean((estimate[small] > 8.).astype(float) - (baseline[small] > 8.))
        change_whole = np.mean(np.all((estimate > 8.) == (truth > 8.), axis=1).astype(float)
                               - np.all((baseline > 8.) == (truth > 8.), axis=1))
        scores.append([change_small, change_whole])
    indices = np.random.default_rng(43029).integers(len(groups), size=(2000, len(groups)))
    ranges = np.percentile(np.asarray(scores)[indices].mean(axis=1), (2.5, 97.5), axis=0).T
    return dict(families=len(groups), near_lift_difference_95=ranges[0].tolist(),
                whole_state_difference_95=ranges[1].tolist())


def split_integrity():
    assets, rigs, families, poses = [], [], [], []
    for phase in ('train', 'val', 'test'):
        capture = read(HERE / 'captures' / f'{phase}.json')['rigs']
        assets.append(set(capture))
        rigs.append({str((c['K'], c['R'], c['t'])) for x in capture.values() for c in x})
        rows = read(HERE / 'references' / f'{phase}.json')['examples']
        families.append({r['family'] for r in rows})
        poses.append({r['reference_sha256']['pose.npz'] for r in rows})
    assert all(not (a & b) for sets in (assets, rigs, families, poses) for a, b in combinations(sets, 2))


def run(phase, workers):
    clock = perf_counter()
    selected = read(RESULTS / 'selection.json')
    for name, value in selected['receipts'].items():
        assert digest(HERE / name) == value, name
    assert digest(feet.RESULTS / 'low/weights.pt') == selected['initial_weight_sha256']
    path = RESULTS / 'policy.json'
    if phase == 'test':
        lock = read(path)
        assert lock['network_selection'] == digest(RESULTS / 'selection.json')
        assert lock['solver'] == digest(HERE / 'solve.py')
        assert lock['evaluation'] == digest(HERE / 'evaluate.py')
        policy = lock['selected']
        split_integrity()
    else:
        policy = PRIMARY
    reference_rows, assets, captures = validate(phase)
    work = [(row, assets[row['furniture']], phase, policy) for row in reference_rows]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for cases in pool.map(evaluate_row, work, chunksize=1):
            rows.extend(cases)
            if len(rows) % 28 == 0:
                print(phase, 'reconstructed', len(rows), '/', len(work) * 2, flush=True)
    if phase == 'val':
        trials = [dict(policy=rule, summary=summarize(rows, [row['policies'][index] for row in rows]))
                  for index, rule in enumerate(POLICIES)]
        best = min(trials[1:], key=lambda x: (-x['summary']['physical'], rank(x['summary']),
                                             -x['summary']['whole_state_accuracy']))
        write(path, dict(selected=best['policy'], trials=trials, elapsed_seconds=perf_counter() - clock,
                         network_selection=digest(RESULTS / 'selection.json'), solver=digest(HERE / 'solve.py'),
                         evaluation=digest(HERE / 'evaluate.py')))
        write(RESULTS / 'validation_cases.json', rows)
        print('validation policy', best, flush=True)
    else:
        results = {}
        for name in ARMS:
            results[name] = {key: summarize(group, [r[name] for r in group])
                             for key in ('all', 'bench', 'bed') for group in
                             [[r for r in rows if key == 'all' or r['kind'] == key]]}
            results[name]['paired_interval'] = bootstrap(rows, name)
        detectors = {}
        for profile in ('head_0', 'head_1'):
            truth = torch.tensor([r['ground_truth_mm'] for r in rows])
            estimate = torch.tensor([r[profile]['clamped_mm'] for r in rows])
            detectors[profile] = historical.metrics(estimate, truth)
        current, update = (results[name]['all'] for name in ('current', 'both'))
        big, samples = update['counts']['over_20']
        gate = dict(small_lift=update['near_lift_recall'] >= .80, false_lift=update['false_lift'] <= .10,
                    large_lift=big / samples >= .95, pair_accuracy=update['whole_state_accuracy'] > current['whole_state_accuracy'],
                    foot_height=update['height_mae_mm'] <= current['height_mae_mm'],
                    body=update['body_mm'] <= current['body_mm'] + 1., all_contact=update['physical'] == len(rows))
        write(RESULTS / 'blind.json', dict(capture_sha256=digest(HERE / 'captures/test.json'),
              images=len(captures['images']), policy_sha256=digest(path), cases=rows, detectors=detectors,
              results=results, gates=gate, recommended='both' if all(gate.values()) else 'current',
              elapsed_seconds=perf_counter() - clock))
        print('blind decision', gate, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('val', 'test'))
    parser.add_argument('--workers', default=6, type=int)
    args = parser.parse_args()
    run(args.phase, args.workers)
