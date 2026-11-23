"""Replay frozen geometry heads on the original 128 held-out triplets."""

import argparse

import torch

from cohort import HERE, LOCK, PRIOR
from bar_data import captures, engine, frozen_source, matched, materialize, pack, parent
from bar_metrics import measure, short
from contact_model import with_geometry
from direct_model import digest, read
from geometry_probe import MODES, make_geometry_probe
from run_diagnostics import RESULTS, SEEDS, load_trials, persist


SELECTION = RESULTS / 'geometry_selection.json'
ORIGINAL_SELECTION = PRIOR / 'results' / 'selection.json'
ORIGINAL_EVALUATION = PRIOR / 'results' / 'evaluation.json'
INPUTS = RESULTS / 'heldout_inputs.pt'
INPUT_RECEIPT = RESULTS / 'heldout_inputs.json'
EXPECTED_PAIRS = {'near': 32, 'conflict': 24, 'far': 32}


def load_selection():
    locked = read(SELECTION)
    assert locked['cohort_sha256'] == digest(LOCK)
    assert locked['mode'] in MODES and locked['modes'] == load_trials('geometry', MODES)
    for mode, trials in locked['modes'].items():
        for row in trials:
            assert mode == row['mode'] == row['geometry_mode']
            assert row['cohort_sha256'] == locked['cohort_sha256']
            assert row['probe_sha256'] == digest(HERE / 'geometry_probe.py')
    return locked


def load_inputs(runtime, locator, original):
    assert original['selection_sha256'] == digest(ORIGINAL_SELECTION)
    assert read(ORIGINAL_SELECTION)['blind_sha256'] == digest(PRIOR / 'captures' / 'blind.json')
    expected = {
        'source_evaluation_sha256': digest(ORIGINAL_EVALUATION),
        'source_selection_sha256': digest(ORIGINAL_SELECTION),
        'geometry_selection_sha256': digest(SELECTION),
        'cohort_sha256': digest(LOCK),
        'receipt_count': len(original['blind_receipt']),
        'samples': 128,
        'views_per_sample': 3,
        'pairs': EXPECTED_PAIRS,
    }
    if INPUT_RECEIPT.exists():
        locked = read(INPUT_RECEIPT)
        assert locked == {**expected, 'cache_sha256': digest(INPUTS)}
        cache = torch.load(INPUTS, weights_only=True, map_location='cpu')
        return materialize(runtime, cache)

    [(conditioned, _, _)] = captures(runtime, locator, ((PRIOR, 'blind'),))
    assert conditioned.receipt == original['blind_receipt']
    training_paths = set(read(PRIOR / 'prepared.json')['data_receipt'])
    assert not training_paths.intersection(conditioned.receipt)
    data = with_geometry(conditioned)
    assert data.tokens.shape[:2] == (128, 3)
    assert {tag: len(rows) for tag, rows in matched(data).items()} == EXPECTED_PAIRS
    temp = INPUTS.with_suffix('.pt.part')
    torch.save(pack(data), temp)
    temp.replace(INPUTS)
    persist(INPUT_RECEIPT, dict(expected, cache_sha256=digest(INPUTS)))
    return data


def attached_probe(runtime, source, norm, trial):
    model, stamp = make_geometry_probe(runtime, source, norm, trial['seed'], trial['mode'])
    checkpoint = HERE / trial['selected']['path']
    assert stamp == trial['parent_sha256'] and digest(checkpoint) == trial['selected']['sha256']
    model.head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    return model.eval().requires_grad_(False)


def summarize(model, runtime, norm, data):
    result = measure(runtime, model, norm, data, counterfactual=True)
    assert result['all']['pose']['total'] == len(result['cases']) == 128
    assert all(len(row['raw_69']) == 69 for row in result['cases'])
    return dict(result, selected=short(result))


def changed_crossbars(baseline, result):
    previous = {(r['id'], r['look']): r['crossbar_collision'] for r in baseline['cases']}
    actual = {(r['id'], r['look']): r['crossbar_collision'] for r in result['cases']}
    assert len(previous) == len(actual) == 128 and previous.keys() == actual.keys()
    cleared = sorted(key for key, hit in previous.items() if hit and not actual[key])
    new = sorted(key for key, hit in actual.items() if hit and not previous[key])
    return {'cleared': cleared, 'introduced': new}


def main(prepare_only):
    selection = load_selection()
    original = read(ORIGINAL_EVALUATION)
    runtime, source, norm, locator = engine()
    data = load_inputs(runtime, locator, original)
    print('held-out inputs verified', digest(INPUTS), len(data.items), EXPECTED_PAIRS, flush=True)
    if prepare_only:
        return
    parent_selection, _ = parent()
    records = {}
    for seed in SEEDS:
        baseline_model, baseline_stamp = frozen_source(runtime, source, norm, seed, parent_selection)
        baseline = summarize(baseline_model, runtime, norm, data)
        old = original['seeds'][str(seed)]['previous_B']['selected']
        check_counts = ('pair_joint', 'pair_physical', 'bar', 'action', 'physical', 'joint')
        assert all(baseline['selected'][key] == old[key] for key in check_counts), (seed, baseline['selected'], old)
        baseline['weight_sha256'] = baseline_stamp
        records[str(seed)] = {'previous_B': baseline}
        print(seed, 'previous_B', baseline['selected'], flush=True)
        for mode in MODES:
            trial = next(row for row in selection['modes'][mode] if row['seed'] == seed)
            model = attached_probe(runtime, source, norm, trial)
            report = summarize(model, runtime, norm, data)
            report.update(step=trial['selected']['step'], weight_sha256=trial['selected']['sha256'],
                          crossbar_changes=changed_crossbars(baseline, report))
            records[str(seed)][mode] = report
            print(seed, mode, report['step'], report['selected'],
                  'far swap mm', round(report['paired']['far']['geometry_swap_mm'], 3),
                  'crossbars clear/new', *(len(rows) for rows in report['crossbar_changes'].values()), flush=True)
    persist(RESULTS / 'heldout_geometry.json', dict(
        role='Held out for the diagnostic training; reused from the preceding published blind evaluation.',
        inputs_sha256=digest(INPUTS), input_receipt_sha256=digest(INPUT_RECEIPT),
        geometry_selection_sha256=digest(SELECTION), selected_geometry=selection['mode'],
        replay_runner_sha256=digest(HERE / 'heldout_geometry.py'),
        samples=128, pairs=EXPECTED_PAIRS, seeds=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main(parser.parse_args().prepare_only)
