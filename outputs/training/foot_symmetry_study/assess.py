"""Run the frozen model on disjoint furniture, cameras, and motion families."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import torch

from dataset import HERE, STYLES, digest, feet, preceding, read, triples, validate, verify_separation, write
from diagnose import previous_balanced, readings
from evaluate_feet import estimate_post
from fit_head import RESULTS, load_checkpoint, score_heights
from solve import baseline_fit


def initialize():
    global runtime, body, normal, heads
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    selection = read(RESULTS / 'selection.json')
    heads = {'current': feet.load_head('low'), 'previous_balanced': previous_balanced(),
             'selected': load_checkpoint(selection['selected'])}


def evaluate(task):
    row, asset = task
    with np.load(preceding.reference(row)/'mesh.npz') as archive:
        joints = torch.tensor(archive['joints_m'])
    outputs = []
    for look in STYLES:
        item, = preceding.loaded_inputs(runtime, body, normal, row, look, asset, triples('test'))
        cameras = torch.stack([feet.base.shared.lift.camera_vector(camera) for camera in item['records']])
        result = dict(id=row['id'], family=row['family'], furniture=row['furniture'], kind=asset['kind'],
                      look=look, action=row['action'], truth=item['target'].tolist())
        for name, head in heads.items():
            logits, raw, target = readings(head, item)
            pose, translation, check = baseline_fit(runtime, item, logits, raw)
            summary = estimate_post(runtime, pose, translation, item, joints, cameras, check)
            geometry = check['final']
            result[name] = dict(**summary, state_probability=logits.softmax(-1).tolist(), network_height=target.tolist(),
                                raw_network_height=raw.tolist(), solver_route=check['used'],
                                floor_penetration_mm=geometry['ground_penetration_mm'],
                                furniture_penetration_mm=geometry['maximum_sampled_penetration_mm'],
                                seat_gap_mm=feet.previous.seat_gap(geometry))
        outputs.append(result)
    return outputs


def aggregate(rows, name, field):
    truth = torch.tensor([r['truth'] for r in rows])
    results = [r[name] for r in rows]
    predicted = torch.tensor([x[field] for x in results])
    stats = score_heights(predicted, truth)
    masks = dict(low=(truth > 8.) & (truth <= 14.), near=(truth > 8.) & (truth <= 20.),
                 large=truth > 20., flat=truth <= 8.)
    counts = {label: list(zip(((predicted > 8.) & mask).sum(0).tolist(), mask.sum(0).tolist(), strict=True))
              for label, mask in masks.items()}
    if field == 'feet':
        stats.update(physical=sum(x['supported'] for x in results), body_mm=float(np.mean([x['body_mm'] for x in results])),
                     floor_penetration_max_mm=max(x['floor_penetration_mm'] for x in results),
                     furniture_penetration_max_mm=max(x['furniture_penetration_mm'] for x in results),
                     whole_state_correct=round(stats['whole_state_accuracy'] * len(rows)))
    return dict(**stats, cases=len(rows), counts_lr=counts)


def paired_interval(rows):
    by_family = {}
    for row in rows:
        by_family.setdefault(row['family'], []).append(row)
    values = []
    for cases in by_family.values():
        truth = np.array([r['truth'] for r in cases])
        old = np.array([r['current']['feet'] for r in cases]) > 8.
        new = np.array([r['selected']['feet'] for r in cases]) > 8.
        exact = truth > 8.
        small = (truth > 8.) & (truth <= 14.)
        near = (truth > 8.) & (truth <= 20.)
        values.append([float(new[small].mean() - old[small].mean()),
                       float(new[near].mean() - old[near].mean()),
                       float(np.all(new == exact, axis=1).mean() - np.all(old == exact, axis=1).mean())])
    rng = np.random.default_rng(81225)
    indices = rng.integers(len(values), size=(2000, len(values)))
    ci = np.percentile(np.asarray(values)[indices].mean(1), (2.5, 97.5), axis=0).T.tolist()
    return dict(low_difference=ci[0], near_difference=ci[1], whole_difference=ci[2], families=len(values))


def run(workers):
    clock = perf_counter()
    choose = RESULTS/'selection.json'
    frozen = read(choose)
    for name, expected in frozen['sealed'].items():
        assert digest(HERE/name) == expected, name
    assert digest(feet.RESULTS/'low/weights.pt') == frozen['initial_head_sha256']
    verify_separation()
    test_rows, assets, audit = validate('test')
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        work = [(row, assets[row['furniture']]) for row in test_rows]
        rows = []
        for pair in pool.map(evaluate, work, chunksize=1):
            rows.extend(pair)
            if len(rows) % 32 == 0:
                print('assessed', len(rows), '/', len(test_rows)*2, flush=True)
    results = {}
    for name in ('current', 'previous_balanced', 'selected'):
        results[name] = {'network': aggregate(rows, name, 'network_height'), 'mesh': aggregate(rows, name, 'feet'),
                         **{kind: aggregate([x for x in rows if x['kind']==kind], name, 'feet') for kind in ('bench','bed')}}
    candidate = results['selected']['mesh']
    baseline = results['current']['mesh']
    gates = dict(near=candidate['near_lift_recall'] >= .80, both_sides=min(candidate['low_recall_lr']) >= .70,
                 false_positive=candidate['false_lift'] <= .05, large=candidate['large_recall'] >= .95,
                 both_feet=candidate['whole_state_accuracy'] > baseline['whole_state_accuracy'],
                 height=candidate['height_mae_mm'] <= baseline['height_mae_mm'],
                 body=candidate['body_mm'] <= baseline['body_mm'] + 1.,
                 physical=candidate['physical'] == len(rows))
    write(RESULTS/'blind.json', dict(results=results, gates=gates, selected_profile=frozen['profile'],
          recommended='selected' if all(gates.values()) else 'current', paired_ci=paired_interval(rows),
          test_audit=audit, selection_sha256=digest(choose), cases=rows, elapsed_seconds=perf_counter()-clock))
    print('decision', gates, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    run(parser.parse_args().workers)
