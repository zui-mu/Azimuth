"""Offline contact, finite-pose existence and capsule diagnostics."""

from collections import Counter
from types import FunctionType

import numpy as np
from scipy.spatial.transform import Rotation

from . import seeds
from .acceptance import CONTACT_GAP_M, GROUND_HEIGHT_M, StaticVerifier, contact_measurement
from .body import load_shape_pose, save_shape_pose
from .boundary_funnel import analyze, decode
from .geometry import SURFACE_EPS_M
from .hand_seed import dress_hands
from .p4_stage2_pilot import CHAIR_ARCHIVE, _bound, _pose_sha, _read, _sha, _write
from .p5c_batch_yield import AXES, OPTIONS, load_body, load_cad
from .p5c_proposals import Slot, macro_check, measure, proposal
from .p5d_autopsy import region
from .solver_core import CAPSULES, PAIR_IDS, segment_distance


SIDE = 'chair_side_panel_arm_dev'
CROSS = 'chair_cross_plinth_noarm_dev'
TABLE = 'table_variant'
BENCH = 'bench_variant'
TARGETS = ((SIDE, 'neutral', 'sit'), (SIDE, 'tall_robust', 'sit'),
           (SIDE, 'neutral', 'armrest_double'), (SIDE, 'tall_robust', 'armrest_double'),
           (CROSS, 'neutral', 'sit'), (CROSS, 'tall_robust', 'sit'),
           (TABLE, 'tall_robust', 'brace_double'), (BENCH, 'short_slender', 'bench_squat'))
SHAPE_ORDER = ('short_slender', 'neutral', 'tall_robust')
SEED = 1103
SAMPLES = 48


def contact_deficit(vertices, cad, edge):
    result = contact_measurement(vertices, cad, edge)
    points = vertices[edge['samples']]
    if edge['surface'] == 'ground':
        signed = points[:, 2]-GROUND_HEIGHT_M
        distances = abs(signed)
    else:
        hit = cad.nearest(points, edge['surface'])
        signed = np.einsum('ij,ij->i', points-hit.closest_m, hit.normal)
        distances = hit.distance_m
    window = edge.get('max_gap_m', CONTACT_GAP_M)
    n = len(points)
    if edge['role'] == 'clearance':
        required = n
        gap = np.maximum(0., edge.get('min_gap_m', CONTACT_GAP_M)-(signed if edge['surface']=='ground' else distances))
    else:
        required = 1 if edge['role']=='touch' else max(min(3, n), int(np.ceil(.15*n)))
        gap = np.maximum.reduce((distances-window, -SURFACE_EPS_M-signed, np.zeros(n)))
    result.update(required_count=required, missing_gap_mm=float(np.partition(gap, required-1)[required-1]*1000),
                  max_gap_mm=1000*window)
    return result


def contacts_snapshot(vertices, cad, graph):
    return [contact_deficit(vertices, cad, edge) for edge in graph]


def stratified(count, dimensions, seed):
    rng = np.random.default_rng(seed)
    return np.column_stack([(rng.permutation(count)+rng.random(count))/count for _ in range(dimensions)])


def wide_pose(body, cad, graph, observations, row, *, seated):
    """Reuse analytic IK while sampling anchors in the actual finite regions."""
    dx, dy, stance, lean, height, foot_x, foot_y, palm_y, split = row
    variant = ((dx-.5)*.18, (dy-.5)*.24, .72+.80*stance, (lean-.5)*44, (height-.5)*.20)
    seed_contacts = [edge for edge in graph if edge['surface']!='ground' or not any(
        e['body_part'].endswith('_palm') and e['role']=='support' for e in graph)]

    def anchors(cad, active, regions, rest, offsets, variant, evidence, seat_clearance=False):
        root, points, normals, tilt, elevated, standing = seeds._anchors(
            cad, active, regions, rest, offsets, variant, evidence, seat_clearance)
        for i, side in enumerate(('left', 'right')):
            sign = 2*i-1
            for end in ('sole', 'palm'):
                part = f'{side}_{end}'
                if part not in points:
                    continue
                surface = active.get(part, {}).get('surface', 'ground')
                target = points[part].copy()
                if end == 'sole':
                    target[:2] += (sign*(foot_x-.5)*.24, (foot_y-.5)*.22+sign*(split-.5)*.13)
                else:
                    target[:2] += (sign*(stance-.5)*.13, (palm_y-.5)*.22+sign*(split-.5)*.11)
                if surface != 'ground':
                    lo, hi = seeds._region_bounds(cad, surface, regions)
                    target[:2] = np.clip(target[:2], lo[:2]+.04*(hi-lo)[:2], hi[:2]-.04*(hi-lo)[:2])
                points[part], normals[part] = seeds._surface(cad, surface, target)
        return root, points, normals, tilt, elevated, standing

    # Override globals on a private function object. The solver and seeds module are read-only.
    original = seeds.initial_poses
    local = FunctionType(original.__code__, dict(vars(seeds), _VARIANTS=(variant,), _anchors=anchors))
    q, t = local(body, cad, seed_contacts, observations, max_starts=1, seat_clearance=seated)[0]
    return dress_hands(body, cad, graph, dict(pose_observations=observations, view_axes=AXES), q, t), t


def capsule_values(joints):
    caps = np.asarray(CAPSULES)
    ids = caps[:, :2].astype(int)
    a, b = joints[ids[:, 0]].copy(), joints[ids[:, 1]]
    a[2:4] = .62*a[2:4]+.38*b[2:4]
    i, k = PAIR_IDS.T
    return (caps[i, 2]+caps[k, 2]-segment_distance(a[i], b[i], a[k], b[k]))*1000


LABEL_CAPSULE = {0: 1, 3: 1, 6: 1, 9: 0, 12: 0, 13: 0, 14: 0, 16: 2, 17: 3,
                 18: 4, 19: 5, 20: 4, 21: 5, 1: 6, 2: 7, 4: 8, 5: 9, 7: 8, 8: 9}


def proxy_snapshot(verifier, q, t):
    v, j = decode(verifier.body, q, t)
    exact = verifier._self_intersection(v, q, t, exhaustive=True)
    values = capsule_values(j)
    allowed = {tuple(row) for row in PAIR_IDS.tolist()}
    exact_mapped, unrepresented = set(), Counter()
    for left, right in exact['new_label_pairs']:
        if left in LABEL_CAPSULE and right in LABEL_CAPSULE:
            pair = tuple(sorted((LABEL_CAPSULE[left], LABEL_CAPSULE[right])))
            if pair in allowed:
                exact_mapped.add(pair)
                continue
        unrepresented[region(left, right)] += 1
    fired = {tuple(pair) for pair, value in zip(PAIR_IDS.tolist(), values, strict=True) if value>10.}
    return dict(mesh=bool(exact['new_pairs']), proxy=bool(fired), blocked_exact_pairs=exact['new_pair_count'],
                capsule_depth_mm=values, uncovered=unrepresented,
                pairs=dict(tp=len(fired&exact_mapped), fp=len(fired-exact_mapped), fn=len(exact_mapped-fired),
                           tn=len(allowed-(fired|exact_mapped))))


def _count_chair(path, attempts, body, cad):
    failures, offsets, near = Counter(), [], {}
    for row in attempts:
        if row['cad'] != path or not row['solver_invoked']:
            continue
        out = dict(id=row['id'], shape=row['shape'], action=row['action'])
        snapshots = {}
        for stage, q_key, t_key, digest in (('start', 'seed_q', 'seed_t', 'seed_pose_sha256'),
                                           ('terminal', 'q', 't', 'pose_sha256')):
            q, t = (np.asarray(row[key], dtype=np.float32) for key in (q_key, t_key))
            if _pose_sha(q,t) != row[digest]:
                raise ValueError(f'Archived chair pose mismatch for {row["id"]}')
            v, _ = decode(body[row['shape']], q, t)
            contacts = contacts_snapshot(v, cad, row['decision']['contacts'])
            snapshots[stage] = contacts
            for c in contacts:
                key = (row['shape'], c['body_part'], c['surface'])
                near[key] = min(near.get(key, np.inf), c['missing_gap_mm'])
        missing = [c for c in snapshots['terminal'] if c['status']=='fail']
        if sorted((c['body_part'], c['surface'], c['status']) for c in missing) != sorted(
                tuple(c) for c in row['blockers']['unresolved_contacts']):
            raise ValueError(f'Frozen contact results changed for {row["id"]}')
        failures.update(f'{c["body_part"]}@{c["surface"]}' for c in missing)
        offsets.append(dict(out, **snapshots))
    return dict(rows=offsets, failures=failures, n=len(offsets),
                failed=sum(any(c['status']=='fail' for c in r['terminal']) for r in offsets),
                best_per_shape={f'{shape}/{part}@{surface}': gap for (shape, part, surface), gap in near.items()})


def _certificate(verifier, cad, graph, pose, action):
    proof = verifier.evaluate(*pose, cad, graph)
    v, j = decode(verifier.body, *pose)
    macro, macro_details = macro_check(action, j)
    if action == 'brace_double':
        # Retain the explicitly scoped pose family for the existence claim.
        macro = macro and 15. <= macro_details['forward_lean_deg'] <= 70. and max(macro_details['knee_flex_deg'])<=75.
    if action in ('sit', 'armrest_double'):
        macro = macro and min(macro_details['knee_flex_deg'])>=35. and abs(macro_details['forward_lean_deg'])<=45.
    sides = Counter(region(*p) for p in proof['self_intersection']['new_label_pairs'])
    return dict(status=proof['status'], checks=proof['checks'], macro=macro, macro_details=macro_details,
                cad_faces=proof['cad']['surface_pair_count'], self_pairs=proof['self_intersection']['new_pair_count'],
                self_regions=sides, pelvis_cleared=not sides['pelvis×hip/thigh'],
                original_certificate=proof if proof['status']=='pass' else None,
                contacts=contacts_snapshot(v, cad, graph)), bool(proof['status']=='pass' and macro)


def existence(model, item, locked_cad, target, old_rows, output):
    asset, shape, action = target
    folder = output/'existence'/Slot(*target, 0).id
    if (folder/'results.json').exists():
        return _read(folder/'results.json')
    cad, _ = load_cad(item, surface_sha=locked_cad['surface_sha256'])
    body, atlas = load_body(model, shape)
    verifier = StaticVerifier(body, **OPTIONS)
    start_q, start_t, graph, observations, spec = proposal(body, cad, atlas, Slot(*target, 0))
    decision = analyze(body, cad, start_q, start_t, graph, spec)
    contacts = decision.contacts if decision.accepted else graph
    files = {}
    anchor = CHAIR_ARCHIVE/'diagnostics'/'gn-replay'/asset/'pre-GN.npz'
    known = []
    if asset in (SIDE, CROSS) and anchor.is_file():
        gn_dir = anchor.parents[1]
        receipt = next(row for row in _read(gn_dir/'summary.json')['chairs'] if row['cad_id']==asset)
        q, t, betas = load_shape_pose(_bound(anchor, receipt['stages']['pre-GN']['pose_sha256']))
        files[str(anchor)] = _sha(anchor)
        known.append(('chair_archive' if np.array_equal(betas, body.betas.numpy()) else 'chair_archive_retargeted', (q,t)))
    for row in old_rows:
        if tuple(row[k] for k in ('cad', 'shape', 'action')) != target or row.get('certificate') != 'pass':
            continue
        q, t = (np.asarray(row[key], dtype=np.float32) for key in ('q','t'))
        if _pose_sha(q,t) != row['pose_sha256']:
            raise ValueError(f'Archived existence pose mismatch for {row["id"]}')
        known.append((row['id'], (q,t)))
    sample = stratified(SAMPLES, 9, SEED+TARGETS.index(target))
    wide = [(f'wide_{i:03d}', wide_pose(body, cad, contacts, observations, row, seated=spec.kind=='seated'))
            for i, row in enumerate(sample)]
    rows, seen = [], set()
    folder.mkdir(parents=True, exist_ok=True)
    # Keep q/t matrices beside the row array so every diagnostic point can be decoded again.
    kept_q, kept_t = [], []
    for label, pose in [*known, ('original_start', (start_q, start_t)), *wide]:
        digest = _pose_sha(*pose)
        if digest in seen:
            continue
        seen.add(digest)
        receipt, passed = _certificate(verifier, cad, contacts, pose, action)
        rows.append(dict(id=label, pose_sha256=digest, exists=passed, **receipt))
        kept_q.append(pose[0]); kept_t.append(pose[1])
        if passed:
            save_shape_pose(folder/f'{label}-witness.npz', *pose, body.betas.numpy())
    np.savez(folder/'poses.npz', q=kept_q, t=kept_t, betas=body.betas.numpy())
    result = dict(target=target, n=len(rows), tested_wide=sum(r['id'].startswith('wide_') for r in rows),
                  witnesses=[r['id'] for r in rows if r['exists']], cad_sha256=cad.sha256,
                  initial_funnel=dict(accepted=decision.accepted, reasons=decision.reasons),
                  contact_graph=contacts, inputs_sha256=files, samplers=sample, samples=rows)
    _write(folder/'results.json', result)
    return result


def proxy_cohort(model, cad, target):
    asset, _, action = target
    body, consumers = load_body(model, 'neutral')
    _, _, graph, obs, spec = proposal(body, cad, consumers, Slot(asset, 'neutral', action, 0))
    return [wide_pose(body, cad, graph, obs, row, seated=spec.kind=='seated')
            for row in stratified(12, 9, SEED+TARGETS.index(target))]


def proxy_shapes(model, cads):
    matched = [pose for target in (TARGETS[2], TARGETS[4], TARGETS[6], TARGETS[7])
               for pose in proxy_cohort(model, cads[target[0]], target)]
    result = {}
    for shape in SHAPE_ORDER:
        body, atlas = load_body(model, shape)
        verifier = StaticVerifier(body, **OPTIONS)
        rows = [dict(id=i, pose_sha256=_pose_sha(q,t), **proxy_snapshot(verifier, q, t))
                for i, (q,t) in enumerate(matched)]
        totals = Counter(('tp' if r['proxy'] else 'fn') if r['mesh'] else ('fp' if r['proxy'] else 'tn') for r in rows)
        pairs, uncovered = Counter(), Counter()
        for row in rows:
            pairs.update(row['pairs']); uncovered.update(row['uncovered'])
        result[shape] = dict(n=len(rows), dimensions=measure(body,atlas), pose_confusion=totals,
                             represented_pair_confusion=pairs, unrepresented_exact_faces=uncovered, rows=rows)
    return result
