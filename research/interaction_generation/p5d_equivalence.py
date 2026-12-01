"""Paired P4 fixed-input timing and original certificate comparison for P5D."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .p4_joint_search import run_joint
from .p4_protection import CertifiedCandidate
from .p4_stage2_pilot import AUDIT, ITERATIONS, _evidence, _pose_sha, _write, select_arms
from .p4_stage21_pilot import CASE_IDS, configure_threads, preflight
from .p5d_autopsy import PREFIX


_INPUT = {}
_CLOCKS = ('nearfield_s', 'support_s', 'cad_s', 'exact_self_trial_s', 'exact_steady_s')


def _initialize(model):
    configure_threads()
    cases, scorer, _, _ = preflight(model)
    _INPUT.update(cases={case.id: case for case in cases}, scorer=scorer)


def paired(index):
    ident = CASE_IDS[index]
    case, scorer = _INPUT['cases'][ident], _INPUT['scorer']
    output = {}
    for fast in (False, True) if index % 2 == 0 else (True, False):
        start = perf_counter()
        states, ledger = run_joint(case.local(), case.verifier, case.q, case.t,
                                   max_iterations=ITERATIONS, optimized=fast)
        search_s = perf_counter()-start
        proofs, candidates, intents = {}, [], []
        stamps = [_pose_sha(q, t) for q, t in states]
        for stamp, (q, t) in zip(stamps, states, strict=True):
            proof = case.verifier.evaluate(q, t, case.cad, case.contacts)
            intent = _evidence(scorer, case, q, t, proof)
            candidates.append(CertifiedCandidate.from_report(q, t, proof, intent=intent['intent']))
            intents.append(intent)
            proofs[stamp] = {key: value for key, value in proof.items() if key != 'timing_s'}
        output[fast] = dict(search_s=search_s, pose_sha256=stamps,
                            trial_decisions=[(e['stage'], e['iteration'], e['scale'], e['decision'])
                                             for e in ledger['events']],
                            arms=select_arms(candidates, 'J', 'PJ'), final_intent=intents[-1],
                            support_initial=ledger['support_initial'],
                            timing={key: ledger.get(key, 0.) for key in _CLOCKS}, exact_proofs=proofs)
    base, fast = output[False], output[True]
    return dict(id=ident, baseline=base, optimized=fast,
                same_poses=base['pose_sha256'] == fast['pose_sha256'],
                same_trials=base['trial_decisions'] == fast['trial_decisions'],
                same_arms=base['arms'] == fast['arms'],
                same_intent=base['final_intent'] == fast['final_intent'],
                same_certificate=base['exact_proofs'] == fast['exact_proofs'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.parent.parent != AUDIT.resolve() or not output.parent.name.startswith(PREFIX):
        parser.error('Use an unused subdirectory of the P5D audit root.')
    output.mkdir()
    started = perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_initialize, initargs=(args.model,)) as executor:
        futures = [executor.submit(paired, index) for index in range(len(CASE_IDS))]
        rows = []
        for future in futures:
            row = future.result()
            rows.append(row)
            _write(output/f'{row["id"]}.json', row)
            print(row['id'], {k: v for k, v in row.items() if k.startswith('same_')},
                  f'{row["baseline"]["search_s"]:.2f}s → {row["optimized"]["search_s"]:.2f}s', flush=True)
    times = {arm: np.percentile([r[arm]['search_s'] for r in rows], [50, 90]).tolist()
             for arm in ('baseline', 'optimized')}
    gates = {key: sum(r[key] for r in rows) for key in rows[0] if key.startswith('same_')}
    ratios = [a/b for a, b in zip(times['baseline'], times['optimized'], strict=True)]
    timing_parts = {arm: {field: float(np.median([r[arm]['timing'][field] for r in rows])) for field in _CLOCKS}
                    for arm in times}
    _write(output/'summary.json', dict(cases=len(rows), exact=gates, p50_p90_s=times, speedup=ratios,
                                       medians_s=timing_parts, workers=args.workers, iterations=ITERATIONS,
                                       wall_s=perf_counter()-started))
    if not all(count == len(rows) for count in gates.values()):
        raise SystemExit('P4 exact equivalence gate failed.')


if __name__ == '__main__':
    main()
