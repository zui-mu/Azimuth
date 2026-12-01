"""Run the exact historical proposal matrix once under the selected P5F configuration."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .p4_stage2_pilot import _json_default, _load_scorer, _read, _sha, _write
from .p5c_batch_yield import CASE_SECONDS, ITERATIONS, OPTIONS, _initialize, _run, load_body, load_cad, load_inputs, summarize
from .p5c_proposals import ASSETS, SEED, SHAPES, measure, schedule
from .p5d_autopsy import P5C
from .p5e_probe import P5D
from .p5f2_controls import recovery_class
from .p5f_search import ResearchOptions


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def _run_locked(slot, *, options):
    row = _run(slot,research=options)
    row['outcome'] = (recovery_class(row['initial_certificate'],row['search']['accepted_steps'],row['certificate'])
                      if row['solver_invoked'] else 'funnel_blocked')
    return row


def groups(rows):
    return {f'{cad}/{shape}':summarize([r for r in rows if (r['cad'],r['shape'])==(cad,shape)])
            for cad in ASSETS for shape in SHAPES}


def batch(output):
    from .p5f2_report import write_batch_report

    prelock = output/'configuration.lock.json'
    choice = _read(prelock)
    for key,name in (('p4_sha256','p4.json'),('p5e_sha256','p5e.json'),('prelock_sha256','prelock.json')):
        if _sha(output/'controls'/name)!=choice[key]:
            raise ValueError(f'Locked control receipt changed: {name}')
    dest = output/'batch'
    if dest.exists():
        raise FileExistsError('The single-read batch directory already exists.')
    options = ResearchOptions(**choice['options'])
    model,items,manifest = load_inputs()
    old_d = P5D/'batch'
    old = _read(old_d/'input-lock.json')
    c_lock = _read(P5C/'input-lock.json')
    slots = tuple(slot for cad in ASSETS for shape in SHAPES for slot in schedule(cad,shape))
    old_c_rows = read_rows(P5C/'attempts.jsonl')
    old_d_rows = read_rows(old_d/'attempts.jsonl')
    if len(slots)!=384 or not ([s.id for s in slots]==[r['id'] for r in old_c_rows]==[r['id'] for r in old_d_rows]):
        raise ValueError('Expected precisely the historical 384 ordered slots')
    manifest.update(p5d=old['p5d'],cads={item['id']:load_cad(item)[1] for item in items},
                    scorer=_load_scorer()[1],verifier=OPTIONS,
                    slots=[dict(**asdict(s),id=s.id) for s in slots],
                    scope=dict(training=0,downloads=0,external_api=0,chair_landing=False),
                    git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    limits=dict(iterations_per_start=ITERATIONS,solver_seconds_per_start=CASE_SECONDS,
                                workers=old['limits']['workers'],seed=SEED),
                    command=[sys.executable,'-B','-m','interaction_generation.p5f2_benchmark','--phase','batch',
                             '--output',str(output)], p5f=choice,config_sha256=_sha(prelock),
                    sources_sha256={str(path):_sha(path) for path in (P5C/'attempts.jsonl',old_d/'attempts.jsonl',
                                         P5C/'input-lock.json',old_d/'input-lock.json')})
    manifest['shapes'] = {}
    for shape in SHAPES:
        body,atlas = load_body(model,shape)
        manifest['shapes'][shape] = dict(betas=body.betas.tolist(),measurements=measure(body,atlas))
    del body,atlas
    for key in ('cads','scorer','model_sha256','verifier','limits','slots','shapes'):
        if json.loads(json.dumps(manifest[key],default=_json_default)) != old[key] or old[key]!=c_lock[key]:
            raise ValueError(f'Batch inputs changed for {key}')
    manifest['engine_sha256'] = {name:_sha(Path(__file__).with_name(name)) for name in
        ('p4_joint_search.py','p5f_search.py','p5f2_controls.py','p5f2_batch.py','p5c_batch_yield.py',
         'p5c_proposals.py','p5d_exact_search.py','acceptance.py','dual_track_evaluator.py','semantic_dedup.py')}
    dest.mkdir()
    _write(dest/'input-lock.json',manifest)
    old_rows = {r['id']:r for r in old_d_rows}
    indexed = {}
    began = perf_counter()
    attempt_path = dest/'attempts.jsonl'
    with ProcessPoolExecutor(manifest['limits']['workers'],initializer=_initialize,
                             initargs=(model,items,manifest)) as pool, attempt_path.open('x',encoding='utf8') as out:
        fn = partial(_run_locked, options=options)
        pending = {pool.submit(fn,slot):slot.id for slot in slots}
        for future in as_completed(pending):
            row = future.result()
            key = pending[future]
            if row['id']!=key or key in indexed or row['seed_pose_sha256']!=old_rows[key]['seed_pose_sha256']:
                raise ValueError(f'Changed P5D starting state for {key}')
            if (row['accepted']!=old_rows[key]['accepted'] or
                    json.loads(json.dumps(row['decision']['contacts'],default=_json_default))!=
                    old_rows[key]['decision']['contacts']):
                raise ValueError(f'Changed locked admission or graph for {key}')
            indexed[key] = row
            out.write(json.dumps(row,ensure_ascii=False,allow_nan=False,default=_json_default)+'\n')
            out.flush()
            print(f'{len(indexed)}/384 {key} {row["outcome"]} {row["solver_s"]:.2f}s',flush=True)
    elapsed = perf_counter()-began
    if len(indexed)!=384 or any(_sha(Path(p))!=digest for p,digest in manifest['sources_sha256'].items()):
        raise ValueError('Batch incomplete or a frozen input changed.')
    rows = [indexed[s.id] for s in slots]
    by_group = groups(rows)
    totals = dict(proposals=len(rows),blocked=sum(g['blocked'] for g in by_group.values()),
                  calls=sum(g['calls'] for g in by_group.values()),measured_batch_wall_s=elapsed,
                  outcomes=Counter(row['outcome'] for row in rows))
    _write(dest/'summary.json',dict(totals=totals,groups=by_group,input_lock_sha256=_sha(dest/'input-lock.json')))
    write_batch_report(output,manifest,rows,old_c_rows,old_d_rows,model,items,by_group,totals)
