"""Cross camera azimuth and scene appearance on the same verified physical poses."""
from collections import Counter
import time

import torch

from dataset import HERE, PAIRED, digest, feet, load_split, preceding, read, write
from solve import baseline_fit


def previous_balanced():
    row = read(PAIRED / 'results/selection.json')['selected']
    path = PAIRED / row['path']
    assert digest(path) == row['sha256']
    model = feet.FootNet()
    model.load_state_dict(torch.load(path, weights_only=True)['state'])
    return model.eval()


def readings(head, item):
    with torch.no_grad():
        logits, raw = head(item['low'][None], item['camera'][None], item['prior'][None])
    return logits[0], raw[0], feet.planted_heights(logits, raw)[0]


def evaluate(runtime, sample):
    results = []
    models = {'default': feet.load_head('low'), 'balanced': previous_balanced()}
    for item in sample.items:
        row = item['record']
        output = dict(id=row['id'], family=row['family'], kind=item['asset']['kind'], action=row['action'],
                      look=item['appearance'], rig=item['viewing_group'], ground_truth_mm=item['target'].tolist(),
                      full_body=item['original'].tolist())
        for name, head in models.items():
            logits, height, target = readings(head, item)
            fitted = baseline_fit(runtime, item, logits, height).checks
            output[name] = dict(probability=logits.softmax(-1).tolist(), raw_mm=height.tolist(), target_mm=target.tolist(),
                                final_mm=feet.previous.foot_heights(fitted['final']).tolist(),
                                supported=fitted['collision_free'] and fitted['seat_supported'])
        results.append(output)
    return results


def summary(rows):
    get = {'full_body': lambda x: x['full_body'], 'default': lambda x: x['default']['target_mm'],
           'balanced': lambda x: x['balanced']['target_mm'], 'final': lambda x: x['balanced']['final_mm']}
    comparisons = {}
    for name, measure in get.items():
        outcome = lambda x: tuple(h > 8. for h in measure(x))
        groups = {}
        for look, rig in sorted({(x['look'], x['rig']) for x in rows}):
            selected = [r for r in rows if r['look'] == look and r['rig'] == rig]
            cases = {}
            for action in ('base', 'reach', 'small_left', 'small_right'):
                wanted = [x for x in selected if x['action'] == action]
                cases[action] = dict(total=len(wanted), correct=sum(
                    outcome(x) == tuple(v > 8. for v in x['ground_truth_mm']) for x in wanted),
                    predicted_states=dict(Counter(str(outcome(x)) for x in wanted)))
            groups[f'{look}_{rig}'] = cases
        factors = {}
        for varying, fixed in (('rig', 'look'), ('look', 'rig')):
            paired = {}
            for row in rows:
                paired.setdefault((row['id'], row[fixed]), []).append(row)
            assert all(len(group) == 2 and group[0][varying] != group[1][varying] for group in paired.values())
            factors[varying] = dict(total=len(paired), state_flips=sum(
                outcome(group[0]) != outcome(group[1]) for group in paired.values()))
        comparisons[name] = dict(groups=groups, paired=factors)
    return comparisons


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    observations, receipt = load_split('pilot', runtime, body, normal)
    with torch.no_grad():
        crops = preceding.verify_crops(observations.items, runtime)
    rows = evaluate(runtime, observations)
    metrics = summary(rows)
    write(HERE/'results/diagnostic.json', dict(reference_audit=receipt, crop_audit=crops,
          compares=metrics, cases=rows, elapsed_seconds=time.perf_counter()-started))
    for name, values in metrics.items():
        print(name, values['paired'], flush=True)
