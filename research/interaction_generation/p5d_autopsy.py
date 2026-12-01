"""Read archived pose receipts and remeasure exact blocking self-intersections."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .boundary_funnel import decode
from .fold_diagnostics import _footprint
from .p4_joint_search import _crossing_receipt
from .p4_stage2_pilot import AUDIT, _pose_sha, _read, _sha, _write
from .p5c_batch_yield import _components, _initialize, load_inputs


P5C = AUDIT/'p5c-batch-yield-bench-20261201T030250313867Z'
P5A = AUDIT/'p5-funnel-dual-eval-pilot-20261130T223000Z'
PREFIX = 'p5d-autopsy-speedup-yield-'
_PARTS = ('pelvis', 'left_hip', 'right_hip', 'spine_lower', 'left_knee', 'right_knee',
          'spine_mid', 'left_ankle', 'right_ankle', 'spine_upper', 'left_toes', 'right_toes',
          'neck', 'left_collar', 'right_collar', 'head', 'left_upper_arm', 'right_upper_arm',
          'left_forearm', 'right_forearm', 'left_wrist', 'right_wrist', 'jaw', 'left_eye', 'right_eye')


def region(a, b):
    labels = {a, b}
    if 22 in labels and labels & {12, 15}:
        return 'head×jaw'
    if a <= 3 and b <= 3 and labels & {1, 2}:
        return 'pelvis×hip/thigh'
    if labels & {1, 2} and labels & {4, 5}:
        return 'thigh×shin'
    if labels & {16, 17} and labels & {0, 3, 6, 9, 12, 13, 14}:
        return 'upper_arm×torso'
    if labels & {18, 19} and labels & {16, 17}:
        return 'forearm×upper_arm'
    if labels <= {7, 8, 10, 11}:
        return 'distal_foot'
    return '×'.join(_PARTS[i] if i < len(_PARTS) else 'finger' for i in sorted((a, b)))


def depth_distribution(values):
    values = np.asarray(values)
    if not len(values):
        return dict(n=0, p10_p50_p90_max_mm=None, bins=None)
    return dict(n=len(values), p10_p50_p90_max_mm=np.percentile(values, [10, 50, 90, 100]).tolist(),
                bins=[float(mask.mean()) for mask in (values < .5, (.5 <= values) & (values < 1.), values >= 1.)])


def pair_comparison(seed, tail):
    return dict(seed=len(seed), terminal=len(tail), persistent=len(seed.keys() & tail.keys()),
                new=len(tail.keys()-seed.keys()), cleared=len(seed.keys()-tail.keys()),
                max_depth_reduced=max(tail.values(), default=0.) < max(seed.values(), default=0.)-1.e-5)


def face_depths(vertices, faces, pairs):
    """Maximum local finite-prism intrusion on either surface, in mm."""
    mesh = vertices[faces].astype(float)
    normals = np.cross(mesh[:, 1]-mesh[:, 0], mesh[:, 2]-mesh[:, 0])
    norm = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norm, 1.e-14)[:, None]
    result = {}
    for i, j in pairs:
        depth = 0.
        for a, b in ((i, j), (j, i)):
            if norm[b] > 1.e-14:
                patch = _footprint(mesh[a], mesh[b], normals[b])
                if len(patch):
                    signed = (patch-mesh[b, 0])@normals[b]
                    depth = max(depth, -float(signed.min()))
        result[(i, j)] = depth*1000.
    return result


def measure_pose(body, verifier, pose, contacts):
    vertices, _ = decode(body, *pose)
    receipt = _crossing_receipt(verifier, vertices, *pose, contacts)
    return face_depths(vertices, body.faces, receipt['new_pairs'])


def _audit(row):
    body, _, verifier = _components(row['shape'])
    q0, t0, q, t = (np.asarray(row[key], dtype=np.float32) for key in ('seed_q', 'seed_t', 'q', 't'))
    if (_pose_sha(q0, t0), _pose_sha(q, t)) != (row['seed_pose_sha256'], row['pose_sha256']):
        raise ValueError(f'Archived pose mismatch for {row["id"]}')
    edges = row['decision']['contacts']
    seed = measure_pose(body, verifier, (q0, t0), edges)
    same_pose = row['seed_pose_sha256'] == row['pose_sha256']
    tail = seed if same_pose else measure_pose(body, verifier, (q, t), edges)
    search = row['search']
    attempts = sum(search['events'].values())
    return dict(id=row['id'], cad=row['cad'], shape=row['shape'], action=row['action'],
                timed_out=search['timed_out'], accepted_steps=search['accepted_steps'],
                trials=attempts, observed_iteration_lower_bound=max((attempts+3)//4, search['accepted_steps']),
                identical_pose=same_pose, solver_s=row['solver_s'], events=search['events'],
                seed_pairs=_pair_rows(seed, verifier.face_labels), terminal_pairs=_pair_rows(tail, verifier.face_labels),
                **pair_comparison(seed, tail))


def _pair_rows(pairs, labels):
    return [dict(faces=[a, b], labels=[int(labels[a]), int(labels[b])],
                 region=region(labels[a], labels[b]), depth_mm=depth)
            for (a, b), depth in pairs.items()]


def audit_tall(model):
    from .p4_stage2_pilot import load_cases
    from .p5_integration_pilot import fixture_cases

    key = 'tall_torso_brace_from_upright'
    path = P5A/'cases'/f'{key}.json'
    row = _read(path)
    cases, scorer, _ = load_cases(model)
    case, _, _ = next(item for item in fixture_cases(cases, model, scorer) if item[0].id == key)
    seed = measure_pose(case.body, case.verifier, (case.q, case.t), case.contacts)
    outcome = row['funnel']
    q, t = (np.asarray(outcome[k], dtype=np.float32) for k in ('q', 't'))
    if _pose_sha(q, t) != outcome['pose_sha256']:
        raise ValueError('P5A terminal pose digest mismatch.')
    tail = measure_pose(case.body, case.verifier, (q, t), row['decision']['contacts'])
    expected = outcome['evidence']['strict_certificate']['self_intersection']['new_pair_count']
    if len(tail) != expected:
        raise ValueError('P5A terminal certificate does not match archived blocking count.')
    labels = case.verifier.face_labels
    search = outcome['search']
    iterations = sorted({(e['stage'], e['iteration']) for e in search['events']}) if search['events'] else []
    return dict(id=key, seed_pairs=_pair_rows(seed, labels), terminal_pairs=_pair_rows(tail, labels),
                case_sha256=_sha(path), iterations_with_trials=iterations,
                timed_out=search['timed_out'], **pair_comparison(seed, tail))


def cohort(rows):
    return dict(cases=len(rows), timed_out=sum(r['timed_out'] for r in rows),
                initial_blocked=sum(r['seed'] > 0 for r in rows),
                terminal_blocked=sum(r['terminal'] > 0 for r in rows),
                initially_clear_but_terminal_blocked=sum(r['seed'] == 0 < r['terminal'] for r in rows),
                unchanged_pose=sum(r['identical_pose'] for r in rows),
                timed_out_with_reduced_depth=sum(r['timed_out'] and r['max_depth_reduced'] for r in rows),
                timed_out_with_fewer_pairs=sum(r['timed_out'] and r['terminal'] < r['seed'] for r in rows),
                new_pairs=sum(r['new'] for r in rows), persistent_pairs=sum(r['persistent'] for r in rows),
                seed_regions=Counter(p['region'] for r in rows for p in r['seed_pairs']),
                terminal_regions=Counter(p['region'] for r in rows for p in r['terminal_pairs']),
                seed_depth=depth_distribution([p['depth_mm'] for r in rows for p in r['seed_pairs']]),
                terminal_depth=depth_distribution([p['depth_mm'] for r in rows for p in r['terminal_pairs']]),
                accepted_steps=Counter(r['accepted_steps'] for r in rows),
                timed_out_observed_iteration_lower_bound=Counter(
                    r['observed_iteration_lower_bound'] for r in rows if r['timed_out']),
                trial_decisions={key: sum(r['events'].get(key, 0) for r in rows)
                                 for key in sorted({k for r in rows for k in r['events']})})


def markdown(data):
    lines = ['# P5D 自交解剖、等价提速与批量复测', '', '## 1. 归档自交解剖', '']
    total = data['overall']
    lines.extend([
        f'只读复核 {data["cases"]} 个已求解起点及 P5A 高个撑桌。新增求解 0 次。',
        f'起姿阻断 {total["initial_blocked"]}，终态阻断 {total["terminal_blocked"]}，'
        f'初始清白而终态新增阻断 {total["initially_clear_but_terminal_blocked"]}，'
        f'首尾姿态逐字节相同 {total["unchanged_pose"]}。',
        f'终态共 {total["persistent_pairs"]} 对首尾同 ID 阻断及 {total["new_pairs"]} 对终态新 ID。'
        '首尾面 ID 可区分保留与迁移，途中曾出现且最后消失的面无法追溯。',
        f'310 个超时起点中有 {total["timed_out_with_reduced_depth"]} 个最大穿深下降，'
        f'{total["timed_out_with_fewer_pairs"]} 个阻断对数下降。'
        'P5C 只保存接纳数及试步判因直方图，没有保存逐轮索引。'
        f'按每轮最多四次试步推导的已开始轮数下界分布为 {total["timed_out_observed_iteration_lower_bound"]}。'
        '具体停止轮次及停机前最后一步的变化无法从归档恢复。',
        '',
        '深度为原阻断三角面对有限投影裁片上的双向最大负向距离，不是全身实体穿深。'
        '分箱互斥，依次为 <0.5、0.5–<1、≥1 mm。',
        '',
        '| 家具/体型 | 起 → 终阻断案例 | 起 → 终阻断对 | 终态深度 P10/P50/P90/max mm | 终态分箱 | 起姿主要部位 |',
        '|---|---:|---:|---|---|---|',
    ])
    for key, row in data['groups'].items():
        stats = row['terminal_depth']
        depth = '/'.join(f'{v:.3f}' for v in stats['p10_p50_p90_max_mm'])
        bins = '/'.join(f'{v:.1%}' for v in stats['bins'])
        regions = ', '.join(f'{name} {n}' for name, n in Counter(row['seed_regions']).most_common(3))
        lines.append(f'| {key} | {row["initial_blocked"]} → {row["terminal_blocked"]} | '
                     f'{row["seed_depth"]["n"]} → {stats["n"]} | {depth} | {bins} | {regions} |')
    tall = data['tall']
    tall_regions = Counter(row['region'] for row in tall['terminal_pairs'])
    tall_depth = depth_distribution([row['depth_mm'] for row in tall['terminal_pairs']])
    lines.extend(['', f'P5A 高个双掌撑桌首尾均 {tall["terminal"]} 对，{tall["persistent"]} 对面 ID 保留，'
                  f'{tall["new"]} 对更换，终态部位 {dict(tall_regions)}。终态深度 {tall_depth}。',
                  '', '[分组、首尾深度与部位](autopsy.json) · [逐案例原面对](autopsy-pairs.jsonl)', ''])
    return '\n'.join(lines)


def main(argv=None):
    from .p4_stage21_pilot import configure_threads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = (args.output or AUDIT/f'{PREFIX}{stamp}').resolve()
    if output.parent != AUDIT.resolve() or not output.name.startswith(PREFIX):
        parser.error('Use a new P5D directory under outputs/local_audit.')
    output.mkdir()
    started = perf_counter()
    model, items, _ = load_inputs()
    lock = _read(P5C/'input-lock.json')
    ledger = P5C/'attempts.jsonl'
    rows = [json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines()]
    if [row['id'] for row in rows] != [slot['id'] for slot in lock['slots']] or len(rows) != 384:
        raise ValueError('P5C did not preserve the complete ordered input matrix.')
    invoked = [row for row in rows if row['solver_invoked']]
    with ProcessPoolExecutor(args.workers, initializer=_initialize, initargs=(model, items, lock)) as pool:
        diagnosed = list(pool.map(_audit, invoked))
    original = {entry['id']: entry for entry in map(json.loads,
                 (P5C/'verification'/'terminal-gates.jsonl').read_text(encoding='utf-8').splitlines())}
    if any(original[r['id']]['blocking_self'] != r['terminal'] for r in diagnosed):
        raise ValueError('P5C terminal blocking counts changed.')
    configure_threads()
    tall = audit_tall(model)
    groups = {f'{cad}/{shape}': cohort([r for r in diagnosed if r['cad'] == cad and r['shape'] == shape])
              for cad, shape in sorted({(r['cad'], r['shape']) for r in diagnosed})}
    _write(output/'autopsy.json', dict(cases=len(diagnosed), solver_calls=0, wall_s=perf_counter()-started,
           source=dict(p5c=str(P5C), p5c_lock_sha256=_sha(P5C/'input-lock.json'), ledger_sha256=_sha(ledger),
                       p5a=str(P5A), model_sha256=lock['model_sha256'], argv=sys.argv),
           groups=groups, overall=cohort(diagnosed), tall=tall))
    with (output/'autopsy-pairs.jsonl').open('x', encoding='utf8') as handle:
        for row in diagnosed:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    (output/'REPORT.md').write_text(markdown(_read(output/'autopsy.json')), encoding='utf-8')
    print(output, flush=True)


if __name__ == '__main__':
    main()
