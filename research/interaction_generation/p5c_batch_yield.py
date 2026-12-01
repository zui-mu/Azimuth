"""Replay the 384-start P5C CAD/shape matrix with the existing P4/P5 backend."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from .acceptance import StaticVerifier
from .body import ShapeBodyModel
from .boundary_funnel import analyze, decode
from .dual_track_evaluator import evaluate
from .geometry import OriginalMesh
from .node_b import read_triangular_obj
from .p4_joint_search import run_joint
from .p4_stage2_pilot import AUDIT, ROOT, Case, _bound, _json_default, _load_scorer, _pose_sha, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p5c_proposals import ASSETS, SEED, SHAPES, action_group, inner_walls, macro_check, measure, proposal, schedule
from .semantic_dedup import PoseEntry, deduplicate
from .solver_core import sample_atlas
from .surface_parser import bind_surface_regions


SOURCE = AUDIT / 'p2g-dev-yield-probe-20261129T151100Z'
PREFIX = 'p5c-batch-yield-bench-'
ITERATIONS = 8
CASE_SECONDS = 30.
ORIGINAL_P5B = '3155dd5'
OPTIONS = dict(allow_joint_folds=True, allow_intrinsic_toes=True, allow_thigh_contacts=True)
AXES = np.array([[0., 1., 0.], [0., 0., -1.]])
_RUNTIME = {}


def load_inputs(model_override=None):
    protocol_path = SOURCE/'source'/'protocol.lock.json'
    manifest_path = SOURCE/'cad'/'source-cads.json'
    protocol = _read(protocol_path)
    manifest = _read(manifest_path)
    if manifest['purpose'] != 'development_only':
        raise ValueError('P5C only uses the existing development CAD inventory.')
    model = _bound(model_override or protocol['model'], protocol['model_sha256'])
    return model, manifest['cads'], dict(
        model_sha256=protocol['model_sha256'], model=str(model),
        source_protocol_sha256=_sha(protocol_path), source_manifest_sha256=_sha(manifest_path))


def load_cad(item, *, surface_sha=None):
    asset = item['id']
    if asset not in ASSETS or item['eligible_holdout'] or item['split'] != 'development_pilot':
        raise ValueError(f'Out-of-scope CAD {asset!r}.')
    path = _bound(item['path'], item['file_sha256'])
    surface_path = SOURCE/'source'/'batches'/f'{asset}__b01'/'surfaces.json'
    if surface_sha is not None:
        _bound(surface_path, surface_sha)
    cad, _ = bind_surface_regions(*read_triangular_obj(path), _read(surface_path))
    aliases = {key: [face for region in regions for face in cad.regions[region]]
               for key, regions in item['semantic_regions'].items() if key != 'floor'}
    cad = OriginalMesh(cad.vertices, cad.faces, aliases)
    if not cad.closed or not item['closed']:
        raise ValueError(f'Unclosed CAD {asset!r}.')
    if asset == 'chair_side_panel_arm_dev':
        cad = OriginalMesh(cad.vertices, cad.faces, {**aliases, **inner_walls(cad)})
    return cad, dict(file_sha256=item['file_sha256'], cad_geometry_sha256=cad.sha256,
                     surface_sha256=_sha(surface_path), lineage=item['lineage'],
                     regions={key: len(ids) for key, ids in cad.regions.items()})


def load_body(model, shape):
    body = ShapeBodyModel(model, [*SHAPES[shape], *([0.] * 7)])
    return body, sample_atlas(body)


def dispatch(accepted, solver):
    return solver() if accepted else None


def _initialize(model, items, manifest):
    configure_threads()
    model = _bound(model, manifest['model_sha256'])
    cads = {item['id']: load_cad(item, surface_sha=manifest['cads'][item['id']]['surface_sha256'])[0]
            for item in items}
    scorer, lock = _load_scorer()
    if lock != manifest['scorer']:
        raise ValueError('Worker scorer differs from the P5C input lock.')
    _RUNTIME.update(model=model, cads=cads, bodies={}, scorer=scorer, p5d=manifest.get('p5d'))


def _components(shape):
    bodies = _RUNTIME['bodies']
    if shape not in bodies:
        body, atlas = load_body(_RUNTIME['model'], shape)
        bodies[shape] = (body, atlas, StaticVerifier(body, **OPTIONS))
    return bodies[shape]


def _readings(scorer, ident, graph):
    # These are authored rule-proposal intents, not observations or blinded reference labels.
    clauses = [dict(kind='support' if e['role'] == 'support' else 'contact',
                    part=e['body_part'], surface=e['surface'],
                    value='bearing' if e['role'] == 'support' else 'touch', state='visible',
                    required=True, views=['01_main', '02_aux', '03_aux']) for e in graph]
    return scorer.validate_readings([dict(id=ident, clauses=clauses)])


def _run(slot, *, research=None, expected_input=None):
    started = perf_counter()
    body, atlas, verifier = _components(slot.shape)
    cad, scorer = _RUNTIME['cads'][slot.cad], _RUNTIME['scorer']
    generated = perf_counter()
    q, t, graph, observations, spec = proposal(body, cad, atlas, slot)
    candidate_sha = _pose_sha(q, t)
    previous = _RUNTIME.get('p5d')
    seed_report, repair = None, None
    cleanup_s = 0.
    if previous:
        if candidate_sha != previous['original_seed_sha256'][slot.id]:
            raise ValueError(f'P5D unmodified starting pose differs from P5C for {slot.id}')
        if not spec.under_surface:
            from .p5d_seed_cleanup import clean_template

            began = perf_counter()
            q, seed_report, repair = clean_template(body, verifier, cad, q, t, graph)
            cleanup_s = perf_counter()-began
    screening = perf_counter()
    decision = analyze(body, cad, q, t, graph, spec)
    screened = perf_counter()
    reasons = tuple('spatial_blocked' if r == 'egress_unconfirmed' else r for r in decision.reasons)
    row = dict(**asdict(slot), id=slot.id, proposal_s=screening-generated, funnel_s=screened-screening,
               accepted=decision.accepted, reasons=reasons, raw_reasons=decision.reasons,
               decision=asdict(decision), seed_pose_sha256=_pose_sha(q, t), seed_q=q, seed_t=t,
               requested_topology=[(e['body_part'], e['surface'], e['role']) for e in graph],
               space='under' if spec.under_surface else 'on', solver_s=0., eval_s=0., solver_invoked=False,
               a=dict(physical=False, joint=False), b=dict(physical=False, joint=False))
    if previous:
        row.update(original_seed_sha256=candidate_sha, seed_cleanup=repair, seed_cleanup_s=cleanup_s)
    if expected_input is not None:
        keys = ('seed_pose_sha256','original_seed_sha256','requested_topology','decision','accepted')
        for key in keys:
            if json.loads(json.dumps(row[key],default=_json_default)) != expected_input[key]:
                raise ValueError(f'Frozen pre-solve {key} changed for {slot.id}')

    initial_status = None

    def solve():
        nonlocal initial_status
        adjusted = [dict(o, confidence=o.get('confidence', 1.)*decision.posture_weight)
                    if o['segment'] in {'torso', 'left_thigh', 'right_thigh'} else o for o in observations]
        contacts = list(decision.contacts)
        local = Case(slot.id, slot.action, q, t, (q, t), body, verifier, cad, contacts, adjusted, AXES, [], {}).local()
        initial = seed_report if [dict((k, v) for k, v in e.items() if k != 'tier')
                                  for e in contacts] == graph else None
        if research is not None:
            if initial is None:
                initial = verifier.evaluate(q,t,cad,contacts)
            initial_status = initial['status']
        return run_joint(local, verifier, q, t, max_iterations=ITERATIONS,
                         deadline=screened+CASE_SECONDS,
                         compensation_joints=decision.unlocked_joints,
                         initial_certificate=initial, optimized=bool(previous), research=research)

    result = dispatch(decision.accepted, solve)
    solved = perf_counter()
    if result is not None:
        states, ledger = result
        tail_q, tail_t = states[-1]
        contacts = list(decision.contacts)
        readings = _readings(scorer, slot.id, graph)
        evidence = evaluate(verifier, tail_q, tail_t, cad, contacts, scorer=scorer, readings=readings,
                            decision=decision, spec=spec, anchor=(q, t))
        _, joints = decode(body, tail_q, tail_t)
        category_ok, macro = macro_check(slot.action, joints)
        certificate = evidence['strict_certificate']
        passes = (evidence['track_a'], evidence['track_b'])
        row.update(solver_invoked=True, solver_s=solved-screened, q=tail_q, t=tail_t, joints=joints,
                   pose_sha256=_pose_sha(tail_q, tail_t), topology=[(e['body_part'], e['surface'], e['role'])
                                                                  for e in contacts],
                   search=dict(accepted_steps=len(states)-1, steady_stop=ledger.get('steady_stop'),
                               timed_out=ledger['timed_out'], iterations_started=ledger['started_iterations'],
                               events=Counter(e['decision'] for e in ledger['events'])),
                   a=dict(physical=passes[0]['physical'], joint=passes[0]['intent']['joint']),
                   b=dict(physical=passes[1]['physical'], joint=passes[1]['intent']['joint']),
                   category_ok=category_ok, macro=macro,
                   certificate=certificate['status'], checks=certificate['checks'],
                   strict_cad_pairs=len(certificate['cad']['surface_pairs']),
                   blockers=dict(
                       ground_min_mm=certificate['ground_min_mm'],
                       inside_body_vertices=certificate['cad']['inside_body_vertices'],
                       inside_cad_vertices=certificate['cad']['inside_cad_vertices'],
                       blocking_self_pairs=certificate['self_intersection']['new_pair_count'],
                       unresolved_contacts=[(edge['body_part'], edge['surface'], edge['status'])
                                            for edge in certificate['contacts'] if edge['status'] != 'pass'],
                       nondeclared_clearance_mm=evidence['nondeclared_clearance']['minimum_mm'],
                       shallow_status=evidence['overlap']['status'], shallow_reason=evidence['overlap']['reason']))
        if research is not None:
            row['initial_certificate'] = initial_status
        if previous:
            row['search']['timing_s'] = {key: ledger.get(key, 0.) for key in (
                'nearfield_s', 'support_s', 'cad_s', 'exact_self_trial_s', 'exact_steady_s')}
            row['search']['trace'] = [dict(stage=event['stage'], iteration=event['iteration'],
                                           decision=event['decision'],
                                           self_before=event.get('self_before'), self_trial=event.get('self_trial'))
                                      for event in ledger['events']]
        # Full evidence is retained for viable poses. Failure rows retain the concrete check outcomes.
        if any(track['physical'] for track in passes):
            row['evidence'] = evidence
        row['eval_s'] = perf_counter()-solved
    row['total_s'] = perf_counter()-started
    return row


def summarize(rows):
    search = [row['solver_s'] for row in rows if row.get('solver_invoked')]
    blocked = [row for row in rows if row.get('accepted') is False]
    duration = median(search) if search else None
    result = dict(proposals=len(rows), calls=len(search), blocked=len(blocked),
                  time_caps=sum(row.get('search', {}).get('timed_out', False) for row in rows),
                  reached_wall_budget=sum(elapsed >= CASE_SECONDS for elapsed in search),
                  max_solver_s=max(search, default=0.),
                  reasons=Counter(reason for row in blocked for reason in row['reasons']),
                  exemptions=Counter(edge['reason'] for row in rows for edge in row.get('decision', {}).get('exempted', ())),
                  elapsed_solver_worker_s=sum(search), solver_p50_s=duration,
                  case_worker_s=sum(row.get('total_s', 0.) for row in rows),
                  funnel_worker_s=sum(row.get('funnel_s', 0.) for row in rows),
                  avoided_solver_worker_s_estimate=len(blocked)*duration if duration is not None else None)
    for track in ('a', 'b'):
        selected = [row for row in rows if row[track]['joint'] is True and row['category_ok']]
        if track == 'b':
            selected.sort(key=lambda row: not row['a']['joint'])
        clusters = deduplicate([PoseEntry(row['id'], row['joints'], tuple(map(tuple, row['topology'])), row['space'])
                                for row in selected])
        kept = set(clusters['kept'])
        result[track] = dict(physical=sum(bool(row[track]['physical']) for row in rows),
                             joint=sum(bool(row[track]['joint']) for row in rows), eligible=len(selected),
                             action_counts=Counter(action_group(row['action']) for row in selected if row['id'] in kept),
                             **clusters)
    return result


def main(argv=None):
    from .p5c_review import write_review

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--smoke', action='store_true', help='Run one start per action on neutral shape only.')
    parser.add_argument('--p5d', action='store_true', help='Replay P5C with P5D seed cleanup and exact accelerated search.')
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = (args.output or AUDIT/f'{PREFIX}{stamp}').resolve()
    if args.p5d:
        from .p5d_autopsy import P5C, PREFIX as P5D_PREFIX

        valid_directory = folder.parent.parent == AUDIT.resolve() and folder.parent.name.startswith(P5D_PREFIX)
    else:
        valid_directory = folder.parent == AUDIT.resolve() and folder.name.startswith(PREFIX)
    if not valid_directory or args.workers < 1:
        parser.error('Use a new benchmark audit directory and at least one worker.')
    folder.mkdir()
    body_path, items, manifest = load_inputs(args.model)
    manifest['engine_sha256'] = {name: _sha(Path(__file__).with_name(name)) for name in
                                 ('p5c_batch_yield.py', 'p5c_proposals.py', 'p5c_review.py',
                                  'boundary_funnel.py', 'p4_joint_search.py', 'dual_track_evaluator.py',
                                  'semantic_dedup.py', 'acceptance.py')}
    if args.p5d:
        previous_path = P5C/'attempts.jsonl'
        previous_rows = [json.loads(line) for line in previous_path.read_text(encoding='utf8').splitlines()]
        manifest['p5d'] = dict(p5c_lock_sha256=_sha(P5C/'input-lock.json'),
                              attempts_sha256=_sha(previous_path),
                              original_seed_sha256={row['id']: row['seed_pose_sha256'] for row in previous_rows})
        for name in ('p5d_exact_search.py', 'p5d_seed_cleanup.py', 'p4_support.py'):
            manifest['engine_sha256'][name] = _sha(Path(__file__).with_name(name))
    manifest['scorer'] = _load_scorer()[1]
    manifest['cads'] = {item['id']: load_cad(item)[1] for item in items}
    manifest['git_head'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    manifest['p5b_base'] = ORIGINAL_P5B
    manifest['command'] = [sys.executable, '-B', '-m', 'interaction_generation.p5c_batch_yield',
                           *list(argv if argv is not None else sys.argv[1:])]
    manifest['limits'] = dict(iterations_per_start=ITERATIONS, solver_seconds_per_start=CASE_SECONDS,
                              workers=args.workers, seed=SEED)
    manifest['verifier'] = OPTIONS
    manifest['scope'] = dict(training=0, downloads=0, external_api=0, licensed_heldout_assets=0)
    configure_threads()
    manifest['shapes'] = {}
    for shape in SHAPES:
        body, atlas = load_body(body_path, shape)
        manifest['shapes'][shape] = dict(betas=body.betas.tolist(), measurements=measure(body, atlas))
    del body, atlas
    slots = tuple(slot for cad in ASSETS for shape in SHAPES for slot in schedule(cad, shape)
                  if not args.smoke or (shape == 'neutral' and slot.variant == 0))
    manifest['slots'] = [dict(**asdict(slot), id=slot.id) for slot in slots]
    if args.p5d:
        locked = _read(P5C/'input-lock.json')
        for key in ('cads', 'shapes', 'model_sha256', 'scorer', 'verifier'):
            if json.loads(json.dumps(manifest[key], default=_json_default)) != locked[key]:
                raise ValueError(f'P5D inputs differ from P5C in {key}')
        for key in ('iterations_per_start', 'solver_seconds_per_start', 'seed'):
            if manifest['limits'][key] != locked['limits'][key]:
                raise ValueError(f'P5D search budget differs from P5C in {key}')
        if not args.smoke and (manifest['slots'] != locked['slots'] or args.workers != locked['limits']['workers']):
            raise ValueError('P5D requires the same ordered slots and worker count as P5C.')
    _write(folder/'input-lock.json', manifest)
    started = perf_counter()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_initialize, initargs=(body_path, items, manifest)) as pool:
        with (folder/'attempts.jsonl').open('x', encoding='utf-8') as file:
            for row in pool.map(_run, slots):
                rows.append(row)
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=_json_default)+'\n')
                file.flush()
                print(f"{len(rows)}/{len(slots)} {row['id']} admitted={row['accepted']} "
                      f"A={row['a']['joint']} B={row['b']['joint']} {row['solver_s']:.2f}s", flush=True)
    batch_s = perf_counter()-started
    by_group = {f'{cad}/{shape}': summarize([r for r in rows if r['cad'] == cad and r['shape'] == shape])
                for cad in ASSETS for shape in SHAPES if not args.smoke or shape == 'neutral'}
    totals = dict(proposals=len(rows), blocked=sum(g['blocked'] for g in by_group.values()),
                  calls=sum(g['calls'] for g in by_group.values()), measured_batch_wall_s=batch_s)
    if totals['blocked']+totals['calls'] != len(slots) or len(rows) != len(slots):
        raise ValueError('Incomplete P5C attempt ledger.')
    _write(folder/'summary.json', dict(totals=totals, groups=by_group, input_lock_sha256=_sha(folder/'input-lock.json')))
    write_review(folder, body_path, items, by_group, rows, totals, manifest)
    print(folder, flush=True)


if __name__ == '__main__':
    main()
