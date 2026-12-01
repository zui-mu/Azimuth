"""Paired offline P5 pilot. All fixture edits stay in process and in a new audit."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from .acceptance import StaticVerifier
from .body import ShapeBodyModel, load_shape_pose, save_shape_pose
from .boundary_funnel import BoundarySpec, analyze, decode
from .dual_track_evaluator import evaluate
from .fixture_bank import _CORNERS, _OUTWARD
from .geometry import OriginalMesh
from .node_b import read_triangular_obj
from .p4_joint_search import run_joint
from .p4_stage2_pilot import AUDIT, ITERATIONS, _intent_readings, _pose_sha, _sha, _write
from .p4_stage21_pilot import preflight, configure_threads
from .render_node_b import CAMERAS, PANEL_SIZE, camera_basis, raster
from .semantic_dedup import PoseEntry, deduplicate
from .solver_core import sample_atlas


def solid(boxes, planes):
    levels = [sorted({box[b][i] for box in boxes for b in (0, 1)}) for i in range(3)]
    cells = []
    for index in product(*(range(len(level)-1) for level in levels)):
        midpoint = [(level[i]+level[i+1])/2 for level, i in zip(levels, index)]
        if any(all(a < m < b for a, m, b in zip(low, midpoint, high)) for low, high in boxes):
            cells.append(index)
    present = set(cells)
    vertices, faces, regions = {}, [], {name: [] for name, _, _, _ in planes}
    for index in cells:
        for n, quad in _OUTWARD:
            if tuple(a+b for a, b in zip(index, n)) in present:
                continue
            points = [tuple(level[i+_CORNERS[v][axis]] for axis, (level, i) in enumerate(zip(levels, index)))
                      for v in quad]
            for name, normal, axis, at in planes:
                if n == normal and points[0][axis] == at:
                    regions[name] += [len(faces), len(faces)+1]
            a, b, c, d = [vertices.setdefault(p, len(vertices)) for p in points]
            faces.extend(((a, b, c), (a, c, d)))
    return OriginalMesh(list(vertices), faces, regions)


def panel(region, low, high, *, narrow=False, enclosed=False):
    x, y, z = low
    X, Y, Z = high
    boxes = [(low, high)]
    for a, b in product((x+.015, X-.040), (y+.012, Y-.037)):
        boxes.append(((a, b, 0.), (a+.025, b+.025, z)))
    planes = [(region, (0, 0, 1), 2, Z)]
    if narrow:
        boxes += [((x, y, Z), (-.055, Y, Z+.27)), ((.055, y, Z), (X, Y, Z+.27))]
        planes += [('left_inner', (1, 0, 0), 0, -.055), ('right_inner', (-1, 0, 0), 0, .055)]
    if enclosed:
        boxes += [((x, y, 0.), (x+.05, Y, z)), ((X-.05, y, 0.), (X, Y, z)),
                  ((x, y, 0.), (X, y+.05, z)), ((x, Y-.05, 0.), (X, Y, z))]
    cad = solid(boxes, planes)
    if not cad.closed:
        raise ValueError('P5 control needs a closed solid.')
    return cad


def _support(part, surface, ids):
    return dict(body_part=part, surface=surface, role='support', samples=np.asarray(ids).tolist())


def fixture_cases(cases, model, scorer):
    from .p4_stage2_pilot import CORPUS, _read

    armchair, squat = cases[1], next(c for c in cases if c.id == 'squat_neutral')
    base = cases[0]
    body = ShapeBodyModel(model, [-1., *([0.]*9)])
    q, t = armchair.q.copy(), armchair.t.copy()
    q[[3, 6, 9], 0] += np.deg2rad(1.)
    q[17, 2] -= np.deg2rad(3.)
    q[22, 0] = 0.
    t[1] += .200
    v, _ = decode(body, q, t)
    labels = body.weights.numpy().argmax(axis=1)
    limits = (-.215, -.135, .215, .326)
    x, y, X, Y = limits
    seat_top = .6817
    hips = np.isin(labels, (0, 1, 2, 3))
    hips &= ((v[:, 0] > x) & (v[:, 0] < X) & (v[:, 1] > y) & (v[:, 1] < Y))
    pelvis = np.flatnonzero(hips & (np.abs(v[:, 2]-seat_top) <= .010))
    atlas = sample_atlas(body)
    contacts = [_support('pelvis', 'seat', pelvis),
                *[_support(k, 'ground', atlas[k]) for k in ('left_sole', 'right_sole')]]

    def bind(key, category, body, pose, cad, graph, spec, *, solve=True, reference=None, provenance=None):
        reference = pose if reference is None else reference
        _, joints = decode(body, *reference)
        q, t = pose
        row = replace(base, id=key, family=category, q=q, t=t, reference=reference,
                      body=body, cad=cad, contacts=graph, observations=[],
                      verifier=StaticVerifier(body, **base.source['verifier_options']),
                      readings=_intent_readings(scorer, key, graph, joints),
                      source=dict(provenance=provenance or 'authored_P5_control', cad_geometry_sha256=cad.sha256),
                      archived_terminal=None, archived_first_step=None)
        return row, spec, solve

    fixture = []
    def seat_cad(z, narrow=False):
        return panel('seat', (x, y, z-.035), (X, Y, z), narrow=narrow)

    fixture.append(bind('short_legs_high_seat', 'cross_shape', body, (q, t), seat_cad(seat_top), contacts,
                        BoundarySpec('seated'), provenance=str(armchair.source['reference_pose'])))
    robust = ShapeBodyModel(model, [-.30, 1.05, .35, *([0.]*7)])
    _, robust_j = decode(robust, q, t)
    narrow_top = float(robust_j[0, 2]-.08)
    fixture.append(bind('wide_body_narrow_chair', 'cross_shape', robust, (q, t), seat_cad(narrow_top, True), contacts,
                        BoundarySpec('seated', hip_walls=('left_inner', 'right_inner'))))
    # Bind an anatomical skin patch independently of the CAD intrusion witnesses.
    faces = body.faces
    pelvis_envelope = np.isin(labels, (0, 1, 2, 3, 4, 5, 6)) & (
        np.linalg.norm(v-v[pelvis].mean(axis=0), axis=1) < .20)
    seat_faces = np.flatnonzero(pelvis_envelope[faces].all(axis=1) & (v[faces, 2].max(axis=1) <= seat_top+.045))
    seat_only = [dict(contacts[0], body_face_ids=seat_faces.tolist())]
    lowest = float(v[pelvis, 2].min())
    for key, depth in (('seat_shallow_press', .0015), ('seat_deep_penetration', .006)):
        plane = lowest+depth
        pad = panel('seat', (x, y, plane-.035), (X, .35, plane))
        fixture.append(bind(key, 'overlap', body, (q, t), pad, seat_only,
                            BoundarySpec('seated'), solve=False))

    table_archive = AUDIT / 'interaction-node-b-wrist-seal-20261127T154348-0600' / 'formal'
    table_pose = table_archive / 'table_variant_shaped__solution_1.npz'
    table = next(row for row in _read(CORPUS)['cases'] if Path(row['cad_obj']).name == 'table_variant.obj')
    tq, tt, betas = load_shape_pose(table_pose)
    tall = ShapeBodyModel(model, betas)
    table_cad = OriginalMesh(*read_triangular_obj(Path(table['cad_obj'])), table['regions'])
    table_surface = next(edge['surface'] for edge in table['contacts'] if edge['body_part'].endswith('_palm'))
    tall_atlas = sample_atlas(tall)
    graph = [_support(part, table_surface if part.endswith('_palm') else 'ground', tall_atlas[part])
             for part in ('left_palm', 'right_palm', 'left_sole', 'right_sole')]
    fixture.append(bind('tall_torso_table_brace', 'cross_shape', tall, (tq, tt), table_cad, graph,
                        BoundarySpec('standing_brace'), provenance=str(table_pose)))
    upright = tq.copy()
    upright[[1, 2, 3, 6, 9], 0] *= .45
    fixture.append(bind('tall_torso_brace_from_upright', 'cross_shape', tall, (upright, tt), table_cad, graph,
                        BoundarySpec('standing_brace'), reference=(tq, tt), provenance=str(table_pose)))
    fixture_graph = [dict(edge, surface='table_top') if edge['body_part'].endswith('_palm') else edge for edge in graph]
    cheap = panel('table_top', (-.465, .23, .18), (.465, .835, .22))
    fixture.append(bind('too_low_for_standing_brace', 'cross_shape', tall, (upright, tt), cheap, fixture_graph,
                        BoundarySpec('standing_brace'), reference=(tq, tt)))
    medium = panel('table_top', (-.465, .23, .89), (.465, .835, .93))
    fixture.append(bind('tall_torso_lower_table', 'cross_shape', tall, (tq, tt), medium, fixture_graph,
                        BoundarySpec('standing_brace'), provenance=str(table_pose)))

    sq, st = (a.copy() for a in squat.reference)
    st[1] -= .420
    feet = [dict(edge, surface='ground') for edge in squat.contacts]
    under = panel('top', (-1., -1., 1.60), (1., 1., 1.64))
    fixture.append(bind('under_table_squat', 'under', squat.body, (sq, st), under, feet,
                        BoundarySpec('under', 'top')))
    beside = st.copy()
    beside[0] -= 2.
    fixture.append(bind('beside_table_squat', 'under', squat.body, (sq, beside), under, feet,
                        BoundarySpec('under', 'top')))
    pq, pt = np.zeros_like(sq), np.zeros_like(st)
    pq[0, 0] = np.deg2rad(92.)
    pv, _ = decode(squat.body, pq, pt)
    pt[1] = .001-pv[:, 2].min()
    pv, _ = decode(squat.body, pq, pt)
    core = np.isin(squat.body.weights.numpy().argmax(axis=1), (0, 3, 6, 9))
    prone = panel('top', (-1., -1., .40), (1., 1., .44))
    fixture.append(bind('under_table_prone', 'under', squat.body, (pq, pt), prone,
                        [_support('pelvis', 'ground', np.flatnonzero(core & (pv[:, 2] <= .010)))],
                        BoundarySpec('under', 'top')))
    return fixture


def _spec(case):
    if case.family in {'chair', 'chair_witness'} or any(e['body_part'] == 'pelvis' for e in case.contacts):
        return BoundarySpec('seated')
    return BoundarySpec('standing_brace' if case.family == 'table' else 'squat')


def _search(case, decision, deadline):
    contacts = case.contacts if decision is None else list(decision.contacts)
    started = perf_counter()
    if decision is not None and not decision.accepted:
        return None
    observations = case.observations
    if decision and decision.posture_weight < 1.:
        observations = [dict(o, confidence=o.get('confidence', .75)*decision.posture_weight)
                        if o['segment'] in {'torso', 'left_thigh', 'right_thigh'} else o for o in observations]
    local = replace(case, contacts=contacts, observations=observations).local()
    states, ledger = run_joint(local, case.verifier, case.q, case.t, max_iterations=ITERATIONS, deadline=deadline,
                               compensation_joints=decision.unlocked_joints if decision else ())
    return states[-1], dict(search_s=perf_counter()-started, steps=len(states)-1,
                            timed_out=ledger['timed_out'], events=ledger['events'],
                            steady_stop=ledger.get('steady_stop'))


def _same_input(case, decision):
    source = [{k: v for k, v in dict(e).items() if k != 'tier'} for e in decision.contacts]
    return decision.accepted and source == case.contacts and not decision.unlocked_joints


def _read_search_replay(folder, locked, engine, seconds):
    if folder is None:
        return {}
    receipt = json.loads((folder/'input-lock.json').read_text(encoding='utf-8'))
    previous = receipt['p4']
    if (receipt['case_seconds'] != seconds or receipt['sources_sha256']['p4_joint_search.py'] !=
            engine['p4_joint_search.py'] or receipt['iterations'] != ITERATIONS or
            receipt['starts'] != 1 or receipt['p4']['scorer'] != locked['scorer'] or
            receipt['p4']['engine_sha256'] != locked['engine_sha256'] or
            [e['pose_sha256'] for e in previous['cases']] != [e['pose_sha256'] for e in locked['cases']]):
        raise ValueError('Archived P4 inputs, search source, or budget do not match this replay.')
    rows = {}
    for entry in locked['cases']:
        path = folder/'cases'/f"{entry['id']}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding='utf-8'))
            if row['id'] != entry['id'] or row['group'] != 'p4':
                raise ValueError('Wrong P4 row in the search replay directory.')
            arm = row['control']
            q, t = (np.asarray(arm[k], dtype=np.float32) for k in ('q', 't'))
            if arm['pose_sha256'] != _pose_sha(q, t):
                raise ValueError('P4 replayed pose digest changed.')
            if not arm['search']['timed_out']:
                rows[row['id']] = ((q, t), arm['search'])
    return rows


def _evaluated(case, scorer, spec, decision, outcome, *, blocked=False):
    pose, run = outcome if outcome is not None else ((case.q, case.t), dict(search_s=0., steps=0, timed_out=False))
    # A rejected preflight can still be audited on its unchanged input pose.
    graph = list(decision.contacts) if decision else case.contacts
    evidence = evaluate(case.verifier, *pose, case.cad, graph, scorer=scorer, readings=case.readings,
                        spec=spec, decision=decision, anchor=(case.q, case.t))
    return dict(q=pose[0], t=pose[1], pose_sha256=_pose_sha(*pose), search=run,
                skipped=blocked, evidence=evidence)


def _render(case, row, path):
    v, _ = decode(case.body, row['q'], row['t'])
    tris = v[case.body.faces]
    cad = case.cad.triangles
    flashes = row['evidence']['strict_certificate']['cad']['surface_pairs']
    affected = [a for a, _ in flashes]
    figures = Image.new('RGB', (3*PANEL_SIZE[0], PANEL_SIZE[1]+23), 'white')
    draw = ImageDraw.Draw(figures)
    scene = np.vstack((v, case.cad.vertices))
    for i, view in enumerate(CAMERAS):
        basis = camera_basis(view)
        bounds = scene @ basis[:, :2]
        low, high = bounds.min(axis=0), bounds.max(axis=0)
        scale = float(min((np.asarray(PANEL_SIZE)-32)/np.maximum(high-low, 1.e-8)))
        image = raster(tris, cad, (basis, (low+high)/2, scale), affected, [.31, .60, .79])
        if affected:
            overlay = ImageDraw.Draw(image, 'RGBA')
            projected = ((tris[sorted(set(affected))] @ basis[:, :2])-(low+high)/2)*scale+np.asarray(PANEL_SIZE)/2
            projected[:, :, 1] = PANEL_SIZE[1]-projected[:, :, 1]
            for triangle in projected:
                overlay.polygon(list(map(tuple, triangle)), outline=(228, 26, 44, 160))
        figures.paste(image, (i*PANEL_SIZE[0], 23))
        draw.text((i*PANEL_SIZE[0]+10, 5), f'{case.id} / {view} / red = exact crossing', fill='black')
    figures.save(path)


def _dedup_pool(cases):
    seat = next(c for c in cases if c.id == 'short_legs_high_seat')
    under = next(c for c in cases if c.id == 'under_table_squat')
    _, j = decode(seat.body, seat.q, seat.t)
    _, uj = decode(under.body, under.q, under.t)
    shifted = j+[.1, 0., 0.]
    q = seat.q.copy()
    q[20, 0] += np.deg2rad(7.)
    _, wrist = decode(seat.body, q, seat.t)
    lean = j.copy()
    lean[12:22, 1] += .22
    order = np.arange(len(j))
    for left, right in ((1, 2), (4, 5), (7, 8), (13, 14), (16, 17), (18, 19), (20, 21)):
        order[[left, right]] = [right, left]
    mirrored = j[order]*[-1., 1., 1.]
    sit = (('pelvis', 'seat', 'support'),)
    entries = [PoseEntry('upright_seat', j, sit, 'on'), PoseEntry('shift_same_seat', shifted, sit, 'on'),
                        PoseEntry('wrist_micro_rotation', wrist, sit, 'on'),
                        PoseEntry('mirrored_seat', mirrored, sit, 'on'), PoseEntry('forward_lean', lean, sit, 'on'),
                        PoseEntry('armrest_touch', j, (*sit, ('left_palm', 'left_armrest', 'touch')), 'on'),
                        PoseEntry('under_table_squat', uj, (), 'under'), PoseEntry('on_table_squat', uj, (), 'on')]
    paired = [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 2), (0, 5, 2), (6, 7, 2), (4, 7, 2)]
    slices = []
    for a, b, expected in paired:
        result = deduplicate((entries[a], entries[b]))
        slices.append(dict(pair=[entries[a].id, entries[b].id], expected=expected,
                           actual=len(result['kept']), mapping=result['representative']))
    return dict(deduplicate(entries), pair_controls=slices)


def _report(rows, dedup, elapsed):
    lines = ['# P5 联合小规模实测', '', '每格标记物理和联合通过。科研原证书与 P5 增强项分开记账。', '',
             '| 案例 | 预检 | 对照原证书 | 漏斗原证书 | 对照 A / B | 漏斗 A / B | 对照 / 漏斗求解 s |',
             '| --- | --- | --- | --- | --- | --- | ---: |']
    for row in rows:
        control, with_funnel = row['control'], row['funnel']
        def verdict(r):
            return ' / '.join('通过' if r['evidence'][key]['intent']['joint'] else
                              '仅物理' if r['evidence'][key]['physical'] else '失败' for key in ('track_a', 'track_b'))
        pre = '放行' if row['decision']['accepted'] else ', '.join(row['decision']['reasons'])
        lines.append(f"| {row['id']} | {pre} | {control['evidence']['strict_certificate']['status']} | "
                     f"{with_funnel['evidence']['strict_certificate']['status']} | {verdict(control)} | {verdict(with_funnel)} | "
                     f"{control['search']['search_s']:.2f} / {with_funnel['search']['search_s']:.2f} |")
    for group in ('p4', 'cross_shape', 'under', 'overlap'):
        cases = [r for r in rows if r['group'] == group]
        for arm in ('control', 'funnel'):
            counts = [sum(r[arm]['evidence'][key]['intent']['joint'] for r in cases) for key in ('track_a', 'track_b')]
            lines += ['', f'- {group} {arm} 联合通过 A {counts[0]}/{len(cases)}，B {counts[1]}/{len(cases)}。']
    saved = sum(r['control']['search']['search_s'] for r in rows if not r['decision']['accepted'])
    lines += ['', f'漏斗提前拦截 {sum(not r["decision"]["accepted"] for r in rows)} 格。对应旁路实跑耗时 {saved:.2f} s。',
              f'语义池由 {len(dedup["representative"])} 个控制候选合并为 {len(dedup["kept"])} 个。此池评估区分度，单独保留语义与几何计数。',
              f'总墙时 {elapsed:.1f} s。逐案 JSON 附原网格证书、接触角色与豁免、支撑裕量、浅压面证据和耗时。']
    return '\n'.join(lines)+'\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--replay-search-from', type=Path, help='Reuse hashed P4 baseline arm searches from a previous P5 receipt.')
    p.add_argument('--case-seconds', type=float, default=150.)
    args = p.parse_args(argv)
    configure_threads()
    start = perf_counter()
    output = args.output or AUDIT / datetime.now(timezone.utc).strftime('p5-funnel-dual-eval-pilot-%Y%m%dT%H%M%SZ')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'cases').mkdir()
    (output/'renders').mkdir()
    cases, scorer, locked, archived = preflight(args.model)
    fixtures = fixture_cases(cases, locked['model'], scorer)
    groups = [('p4', c, _spec(c), True) for c in cases]+[(c.family, c, s, do) for c, s, do in fixtures]
    engine = {name: _sha(Path(__file__).with_name(name)) for name in ('boundary_funnel.py', 'dual_track_evaluator.py',
              'p5_contact_overlap.py', 'semantic_dedup.py', 'p4_joint_search.py', Path(__file__).name)}
    replay = _read_search_replay(args.replay_search_from, locked, engine, args.case_seconds)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[2], text=True).strip()
    _write(output/'input-lock.json', dict(p4=locked, sources_sha256=engine, commit_at_run=revision,
           case_seconds=args.case_seconds, starts=1, iterations=ITERATIONS, replayed_controls=sorted(replay),
           replay_lock_sha256=_sha(args.replay_search_from/'input-lock.json') if args.replay_search_from else None,
           controls=[dict(id=c.id, q=c.q, t=c.t, betas=c.body.betas.numpy(), contacts=c.contacts, cad_sha256=c.cad.sha256,
                          spec=asdict(s), source=c.source, evaluation_only=c.readings) for c, s, _ in fixtures]))
    rows = []
    for group, case, spec, solve in groups:
        tick = perf_counter()
        decision = analyze(case.body, case.cad, case.q, case.t, case.contacts, spec)
        preflight_s = perf_counter()-tick
        control = replay.get(case.id)
        if solve and control is None:
            control = _search(case, None, perf_counter()+args.case_seconds)
        variant = (control if _same_input(case, decision) else
                   _search(case, decision, perf_counter()+args.case_seconds)) if solve else None
        row = dict(id=case.id, group=group, decision=asdict(decision), preflight_s=preflight_s,
                   prior_control_search=case.id in replay,
                   paired_search_reused=bool(solve and _same_input(case, decision)),
                   control=_evaluated(case, scorer, spec, None, control),
                   funnel=_evaluated(case, scorer, spec, decision, variant, blocked=not decision.accepted),
                   old_p4=archived[case.id]['joint']['arms'] if group == 'p4' else None)
        _write(output/'cases'/f'{case.id}.json', row)
        print(case.id, row['control']['evidence']['strict_certificate']['status'],
              row['funnel']['evidence']['strict_certificate']['status'], decision.reasons,
              round(perf_counter()-tick, 2), flush=True)
        if group != 'p4' or case.family == 'chair_witness':
            _render(case, row['funnel'], output/'renders'/f'{case.id}.png')
        if group != 'p4':
            np.savez_compressed(output/'cases'/f'{case.id}-cad.npz', vertices=case.cad.vertices, faces=case.cad.faces)
            save_shape_pose(output/'cases'/f'{case.id}-final.npz', row['funnel']['q'], row['funnel']['t'], case.body.betas)
        rows.append(row)
    dedup = _dedup_pool([c for c, _, _ in fixtures])
    _write(output/'dedup.json', dedup)
    (output/'REPORT.md').write_text(_report(rows, dedup, perf_counter()-start), encoding='utf-8')
    print(output, flush=True)


if __name__ == '__main__':
    main()
