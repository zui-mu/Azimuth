"""Run read-only P5F-1 geometry and original-trajectory gate diagnostics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .body import load_shape_pose
from .boundary_funnel import decode
from .p4_stage2_pilot import AUDIT, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p5c_batch_yield import load_body, load_cad, load_inputs
from .p5e_probe import P5D
from .p5f_geometry import BENCH, CROSS, SIDE, TABLE, SAMPLES, SEED, SHAPE_ORDER, TARGETS
from .p5f_geometry import _count_chair, contacts_snapshot, existence, proxy_shapes


P5E = AUDIT/'p5e-starting-pose-lever-probe-20261201T0512014429448Z'
PREFIX = 'p5f1-diagnostic-'


def geometry(output, workers):
    started = perf_counter()
    model, items, metadata = load_inputs()
    inventory = {x['id']: x for x in items}
    locked = _read(P5D/'batch'/'input-lock.json')['cads']
    attempts_path = P5D/'batch'/'attempts.jsonl'
    with attempts_path.open(encoding='utf-8') as stream:
        attempts = list(map(json.loads, stream))
    combos = [(model, inventory[target[0]], locked[target[0]], target,
               [r for r in attempts if r.get('certificate')=='pass' and r['cad']==target[0]], output)
              for target in TARGETS]
    lock = dict(model=metadata, seed=SEED, samples_per_target=SAMPLES,
           targets=TARGETS, cad_bindings=locked, p5d_attempts_sha256=_sha(attempts_path),
           p5e_input_sha256=_sha(P5E/'input-lock.json'))
    lock_path = output/'geometry-input-lock.json'
    if lock_path.exists():
        previous = _read(lock_path)
        previous.pop('workers', None)
        if previous != json.loads(json.dumps(lock)):
            raise ValueError('Cannot resume geometry diagnostics with changed inputs')
    if not lock_path.exists():
        _write(lock_path, lock)
    pool = ProcessPoolExecutor(workers, initializer=configure_threads) if workers>1 else nullcontext()
    with pool as executor:
        pending = [executor.submit(existence, *task) for task in combos] if executor else None
        if not all((output/p).exists() for p in ('chair-contacts.json','capsules.json')):
            cads = {asset: load_cad(inventory[asset], surface_sha=locked[asset]['surface_sha256'])[0]
                    for asset in (SIDE, CROSS, TABLE, BENCH)}
            bodies = {shape: load_body(model, shape)[0] for shape in SHAPE_ORDER}
            chairs = {asset: _count_chair(asset, attempts, bodies, cads[asset]) for asset in (SIDE, CROSS)}
            path = P5E/'cases'/f'{SIDE}__neutral__armrest_double__00'
            archive = _read(path/'results.json')
            graph = _read(P5E/'input-lock.json')['cases'][archive['id']]['solved_graph']
            q,t,betas = load_shape_pose(path/'raw_start-final.npz')
            np.testing.assert_array_equal(betas, bodies['neutral'].betas.numpy())
            chairs['p5e_side'] = dict(id=archive['id'], contacts=contacts_snapshot(
                decode(bodies['neutral'], q, t)[0], cads[SIDE], graph), pose_sha256=_sha(path/'raw_start-final.npz'))
            _write(output/'chair-contacts.json', chairs)
            print('P5D chair contact measurements complete', flush=True)
            _write(output/'capsules.json', proxy_shapes(model, cads))
            print('Matched capsule cohort complete', flush=True)
        rows = ([item.result() for item in pending] if pending is not None else
                [existence(*task) for task in combos])
    _write(output/'geometry-summary.json', dict(seconds=perf_counter()-started,
           targets=[{k:v for k,v in r.items() if k not in ('samples','samplers')} for r in rows]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--section', choices=('all','geometry','replay','report'), default='all')
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.parent != AUDIT.resolve() or not out.name.startswith(PREFIX) or args.workers<1:
        parser.error('Use a P5F-1 audit directory and positive worker count.')
    out.mkdir(exist_ok=args.section!='all')
    configure_threads()
    if args.section in ('all','geometry'):
        if (out/'geometry-summary.json').exists():
            parser.error('This directory already contains a completed geometry diagnostic.')
        geometry(out,args.workers)
    if args.section in ('all','replay'):
        from .p5f_replay import replay

        if (out/'replay-input-lock.json').exists():
            parser.error('Choose a fresh directory for trial replay.')
        replay(P5E, out, args.workers)
    if args.section in ('all','report'):
        from .p5f_report import report

        if (out/'REPORT.md').exists():
            parser.error('This directory already contains a P5F-1 report.')
        report(out, sys.executable)


if __name__=='__main__':
    main()
