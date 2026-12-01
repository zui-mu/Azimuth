"""Bounded construction of local witness candidates. No product solver is invoked."""

from collections import Counter
from itertools import product
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from . import seeds
from .body import save_shape_pose
from .boundary_funnel import analyze, decode
from .dual_track_evaluator import evaluate
from .hand_seed import _world_rotations
from .p4_stage2_pilot import _pose_sha, _read, _write
from .p5c_batch_yield import _readings
from .p5c_proposals import Slot, macro_check, proposal
from .p5d_autopsy import face_depths, region
from .p5d_seed_cleanup import opened_shoulders
from .p5f_geometry import BENCH, SIDE, TABLE, stratified


DESIGNS = (
    dict(target=(BENCH, 'short_slender', 'bench_squat'), seed=1103, seed_count=3, seconds=180,
         stages=[dict(name='free_arms', count=20, bounds=dict(abduct_deg=[0, 24],
                     forward_deg=[-10, 18], elbow_flex_deg=[-12, 18]))]),
    dict(target=(SIDE, 'neutral', 'armrest_double'), seed=1104, seed_count=2, seconds=240,
         stages=[dict(name='hold_palms_feet', count=20,
                      bounds=dict(seat_drop_mm=[-12, 0], foreaft_mm=[-7, 7])),
                 dict(name='finite_armrest_slide', count=16,
                      bounds=dict(seat_drop_mm=[-12, 0], foreaft_mm=[-10, 10],
                                  palm_slide_mm=[-20, 20], lean_deg=[-8, 8], elbow_out_mm=[-15, 20]))]),
    dict(target=(TABLE, 'tall_robust', 'brace_double'), seed=1105, seed_count=3, seconds=300,
         stages=[dict(name='joint_counterbalanced_brace', count=24,
                      bounds=dict(stance_per_side_mm=[-22, 35], foot_back_mm=[-35, 30],
                                  pelvis_foreaft_mm=[-30, 28], pelvis_height_mm=[-14, 42],
                                  pelvis_pitch_deg=[-15, 12], lean_deg=[-12, 14],
                                  palm_slide_mm=[-42, 42]))]),
)


def bounded_rows(bounds, count, seed):
    limits = np.array(list(bounds.values()))
    values = limits[:, 0] + stratified(count, len(bounds), seed)*np.diff(limits, axis=1)[:, 0]
    return [dict(zip(bounds, row, strict=True)) for row in values]


def witness_status(rows):
    if any(r['strict'] and r['semantic'] for r in rows):
        return 'certified_witness_found'
    return 'not_found_within_tested_bounds'


def get_sources(design, archived, poses):
    rows = archived['samples']
    asset = design['target'][0]

    def ranking(row):
        lower = sum(n for name, n in row['self_regions'].items() if
                    name not in ('upper_arm×torso', 'right_upper_arm×right_upper_arm',
                                 'left_upper_arm×left_upper_arm', 'forearm×upper_arm'))
        lack = sum(c['status'] != 'pass' and c['body_part'] != 'pelvis' for c in row['contacts'])
        return (not row['macro'], lack, row['cad_faces'], row['checks']['support'] != 'pass',
                lower if asset == BENCH else row['self_pairs'], row['self_pairs'], row['id'])

    if len(rows) != len(poses['q']) or len(rows) != len(poses['t']):
        raise ValueError('P5F-1 pose row count differs from the existence receipt.')
    candidates = sorted(enumerate(rows), key=lambda pair: ranking(pair[1]))
    if asset == SIDE:
        original = next(pair for pair in candidates if pair[1]['id'] == 'original_start')
        other = [pair for pair in candidates if pair[1]['id'] != 'original_start' and
                 all(c['status'] == 'pass' for c in pair[1]['contacts'] if c['body_part'] != 'pelvis')]
        candidates = [original, *other]
    result = []
    for index, row in candidates[:design['seed_count']]:
        pose = poses['q'][index], poses['t'][index]
        if _pose_sha(*pose) != row['pose_sha256']:
            raise ValueError('P5F-1 pose hash mismatch.')
        result.append(dict(id=row['id'], index=index, pose_sha256=row['pose_sha256']))
    return result


def _set(q, index, matrix):
    q[index] = Rotation.from_matrix(matrix).as_rotvec()


def _align_chains(body, q, t, reference, feet, palms, elbow_out_m):
    """Align requested wrist/ankle centers with preserved end frames and seed poles."""
    rq, rt = reference
    _, old_joints = decode(body, rq, rt)
    _, joints = decode(body, q, t)
    old_frames = _world_rotations(body, rq)
    frames = _world_rotations(body, q)
    c = body.model_to_chair.numpy().astype(float)
    rest = body.rest_joints.numpy().astype(float)
    for side, (start, middle, end, _) in enumerate(seeds._LEGS):
        pole = old_joints[middle]-old_joints[start]
        upper, lower = rest[middle]-rest[start], rest[end]-rest[middle]
        thigh, shin = seeds._leg_frames(joints[start], feet[side], pole, c@upper, c@lower)
        upper_world = thigh @ c
        lower_local = c.T @ shin @ c
        _set(q, start, frames[body.parents[start-1]].T @ upper_world)
        _set(q, middle, lower_local)
        _set(q, end, (upper_world @ lower_local).T @ old_frames[end])
    for side, (start, middle, end) in enumerate(seeds._ARMS):
        pole = old_joints[middle]-old_joints[start]
        pole[0] += (2*side-1)*elbow_out_m
        upper, lower = rest[middle]-rest[start], rest[end]-rest[middle]
        # Reuse two-bone reach and derive the frames from the seed to preserve skin twist.
        new_upper, new_lower = seeds._two_bone(
            joints[start], palms[side], pole, upper, lower, old_frames[start].T @ [0., 0., 1.], 146.)
        u = seeds._between(old_frames[start]@upper, new_upper@upper) @ old_frames[start]
        l = seeds._between(old_frames[middle]@lower, new_lower@lower) @ old_frames[middle]
        _set(q, start, frames[body.parents[start-1]].T @ u)
        _set(q, middle, u.T @ l)
        _set(q, end, l.T @ old_frames[end])
    return q, t


def construct(body, cad, graph, reference, target, delta):
    q, t = (p.copy() for p in reference)
    if target[0] == BENCH:
        q = opened_shoulders(q, (0, 1), delta['abduct_deg'])
        rest = body.rest_joints.numpy()
        frames = _world_rotations(body, q)
        forward = Rotation.from_euler('x', delta['forward_deg'], degrees=True).as_matrix()
        for side, (shoulder, elbow, wrist) in enumerate(seeds._ARMS):
            parent = frames[body.parents[shoulder-1]]
            _set(q, shoulder, parent.T @ forward @ frames[shoulder])
            hinge = np.cross(rest[elbow]-rest[shoulder],
                             Rotation.from_rotvec(q[elbow]).apply(rest[wrist]-rest[elbow]))
            hinge /= max(np.linalg.norm(hinge), 1.e-9)
            flex = Rotation.from_rotvec(np.deg2rad(delta['elbow_flex_deg'])*hinge)
            q[elbow] = (flex*Rotation.from_rotvec(q[elbow])).as_rotvec()
        return q, t

    c = body.model_to_chair.numpy()
    vertices, joints = decode(body, q, t)
    feet = joints[[7, 8]].astype(float)
    wrists = joints[[20, 21]].astype(float)
    slide = delta.get('palm_slide_mm', 0.)/1000
    for i, part in enumerate(('left_palm', 'right_palm')):
        if slide:
            edge = next(e for e in graph if e['body_part'] == part)
            center = vertices[edge['samples']].mean(axis=0).astype(float)
            before = cad.nearest(center[None], edge['surface']).closest_m[0]
            after = cad.nearest((before+[0., slide, 0.])[None], edge['surface']).closest_m[0]
            wrists[i] += after-before
    if target[0] == SIDE:
        translation = [0., delta['foreaft_mm']/1000, delta['seat_drop_mm']/1000]
    else:
        feet[:, 0] += [-delta['stance_per_side_mm']/1000, delta['stance_per_side_mm']/1000]
        feet[:, 1] -= delta['foot_back_mm']/1000
        translation = [0., delta['pelvis_foreaft_mm']/1000, delta['pelvis_height_mm']/1000]
        pitch = Rotation.from_euler('x', delta['pelvis_pitch_deg'], degrees=True).as_matrix()
        _set(q, 0, c.T @ pitch @ c @ Rotation.from_rotvec(q[0]).as_matrix())
    lean = Rotation.from_euler('x', -delta.get('lean_deg', 0.), degrees=True).as_matrix()
    _set(q, 3, c.T @ lean @ c @ Rotation.from_rotvec(q[3]).as_matrix())
    t += np.asarray(translation) @ c
    return _align_chains(body, q, t, reference, feet, wrists, delta.get('elbow_out_mm', 0.)/1000)


def examine(verifier, cad, graph, pose, target, base_lean):
    proof = verifier.evaluate(*pose, cad, graph)
    mesh, joints = decode(verifier.body, *pose)
    macro, detail = macro_check(target[2], joints)
    lean, knee = detail['forward_lean_deg'], detail['knee_flex_deg']
    if target[0] == TABLE:
        macro &= 15. <= lean <= 70. and max(knee) <= 75.
    if target[0] == SIDE:
        macro &= abs(lean) <= 45. and min(knee) >= 35.
    intersection = proof['self_intersection']
    pairs = intersection['new_pairs']
    depths = list(face_depths(mesh, verifier.body.faces, pairs).values())
    region_depths = {}
    for label_pair, depth in zip(intersection['new_label_pairs'], depths, strict=True):
        name = region(*label_pair)
        region_depths[name] = max(region_depths.get(name, 0.), depth)
    contacts = [dict(part=c['body_part'], surface=c['surface'], status=c['status'],
                     min_distance_mm=c.get('min_distance_mm'), close_count=c.get('close_count'))
                for c in proof['contacts']]
    return dict(strict=proof['status']=='pass', semantic=macro, checks=proof['checks'],
                support=proof['support']['status'], cad_pairs=proof['cad']['surface_pair_count'],
                solid_vertices=proof['cad']['inside_cad_vertices']+proof['cad']['inside_body_vertices'],
                self_pairs=len(pairs), regions=Counter(region(*p) for p in intersection['new_label_pairs']),
                depth_max_mm=max(depths, default=0.), region_max_depth_mm=region_depths,
                motion=dict(**detail, lean_increment_deg=lean-base_lean), contacts=contacts), proof


def _rank(row):
    return (not row['semantic'], row['cad_pairs']+row['solid_vertices'] != 0,
            sum(c['status'] != 'pass' for c in row['contacts']), row['support'] != 'pass',
            row['depth_max_mm'], row['self_pairs'])


def run_probe(folder, design, archive_path, verifier, cad, scorer, atlas, render):
    target = tuple(design['target'])
    folder.mkdir()
    archive = _read(archive_path/'results.json')
    graph = archive['contact_graph']
    with np.load(archive_path/'poses.npz', allow_pickle=False) as cache:
        if not np.array_equal(cache['betas'], verifier.body.betas.numpy()):
            raise ValueError('Probe target betas differ from its frozen source poses.')
        sources = [(s, (cache['q'][s['index']], cache['t'][s['index']])) for s in design['sources']]
    body = verifier.body
    # The frozen graph and P5F1 macros govern witness selection. P5 adaptation is scored after selection.
    raw_q, raw_t, raw_graph, _, spec = proposal(body, cad, atlas, Slot(*target, 0))
    decision = analyze(body, cad, raw_q, raw_t, raw_graph, spec)
    readings = _readings(scorer, Slot(*target, 0).id, raw_graph)
    rows, poses, seen = [], [], set()
    best, selected, certified_n = None, None, 0
    started = perf_counter()
    time_limit = design['seconds']
    hit_deadline = False

    def consider(seed, reference, pose, stage, parameters):
        nonlocal best, selected, certified_n, hit_deadline
        if perf_counter()-started >= time_limit:
            hit_deadline = True
            return
        digest = _pose_sha(*pose)
        if digest in seen:
            return
        seen.add(digest)
        _, joints = decode(body, *reference)
        base_lean = macro_check(target[2], joints)[1]['forward_lean_deg']
        row, proof = examine(verifier, cad, graph, pose, target, base_lean)
        elapsed = perf_counter()-started
        if elapsed > time_limit:
            hit_deadline = True
            return
        row.update(id=f'{stage}-{len(rows):03d}', source=seed, pose_sha256=digest,
                   stage=stage, parameters=parameters, elapsed_s=elapsed)
        rows.append(row)
        poses.append(pose)
        if best is None or _rank(row) < _rank(best[0]):
            best = row, pose, proof
        if row['strict'] and row['semantic']:
            certified_n += 1
            if selected is None or _rank(row) < _rank(selected[0]):
                selected = row, pose, proof

    for source, pose in sources:
        if _pose_sha(*pose) != source['pose_sha256']:
            raise ValueError('Locked P5F-1 pose changed.')
        consider(source['id'], pose, pose, 'source', {})
    for number, stage in enumerate(design['stages']):
        if hit_deadline:
            break
        # The second chair phase is conditional on finding no strict phase-one witness.
        if number and selected is not None:
            break
        points = bounded_rows(stage['bounds'], stage['count'], design['seed']+number)
        if target[0] == SIDE:
            # Test central fore-aft / palm positions at expected millimetre seat corrections.
            fixed = [dict((k, 0.) for k in stage['bounds']) for _ in range(4)]
            for sample, mm in zip(fixed, (-2., -4., -6., -8.), strict=True):
                sample['seat_drop_mm'] = mm
            points[:4] = fixed
        for parameters, (source, pose) in product(points, sources):
            if hit_deadline or perf_counter()-started >= time_limit:
                hit_deadline = True
                break
            candidate = construct(body, cad, graph, pose, target, parameters)
            consider(source['id'], pose, candidate, stage['name'], parameters)
    elapsed = perf_counter()-started
    if not rows:
        raise RuntimeError('Time budget did not allow one complete frozen certificate.')
    result = dict(target=target, classification=witness_status(rows), certified=certified_n,
                  evaluated=len(rows), seconds=elapsed, time_limit_interrupted=hit_deadline,
                  sources=design['sources'], rows=rows)
    reviewed, pose, proof = selected or best
    result['reviewed'] = reviewed['id']
    result['is_witness'] = selected is not None
    save_shape_pose(folder/('witness.npz' if selected else 'best-within-bounds.npz'), *pose, body.betas.numpy())
    _write(folder/'review-certificate.json', proof)
    np.savez(folder/'poses.npz', q=[p[0] for p in poses], t=[p[1] for p in poses], betas=body.betas.numpy())
    if selected:
        scored = evaluate(verifier, *pose, cad, graph, scorer=scorer, readings=readings,
                          certificate=proof, decision=decision, spec=spec, anchor=(raw_q, raw_t))
        def track(name):
            record = scored[name]
            groups = record['support']['groups']
            return dict(physical=record['physical'], joint=record['intent']['joint'],
                        intent=record['intent']['intent'], support_groups=groups,
                        all_patches_ge_4cm2=bool(groups and all(
                            g['effective_projected_area_m2'] >= .0004 for g in groups)))
        result['product'] = dict(a=track('track_a'), b=track('track_b'),
                                 clearance=scored['nondeclared_clearance'],
                                 frozen_intent=scored['frozen_research'])
        _write(folder/'product.json', scored)
    render(folder/'three-view.jpg', body, cad, pose, proof, result['classification'])
    _write(folder/'results.json', result)
    return result
