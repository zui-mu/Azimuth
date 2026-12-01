"""Replay six frozen failures while changing only the pose sent into search."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from subprocess import check_output, list2cmdline
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from .acceptance import StaticVerifier
from .body import ShapeBodyModel, load_shape_pose, save_shape_pose
from .boundary_funnel import analyze, decode
from .dual_track_evaluator import _recovered_rows, evaluate
from .geometry import SURFACE_EPS_M
from .p4_stage2_pilot import AUDIT, _load_scorer, _pose_sha, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p5b_e2e import _score_inputs
from .p5b_inputs import Inputs, NEUTRAL, _replay_armrest, _synthetic
from .p5c_batch_yield import AXES, CASE_SECONDS, ITERATIONS, OPTIONS, _readings, load_body, load_cad, load_inputs
from .p5c_proposals import Slot, macro_check, proposal
from .p5d_autopsy import P5C, _pair_rows, face_depths
from .p5d_exact_search import measure_fast
from .p5e_starts import ARM_LIMIT_DEG, TORSO_LIMIT_DEG, pose_edit, starting_poses, verdict
from .render_node_b import CAMERAS, PANEL_SIZE, family_frames, font, raster
from .solver import JointRefinement, SolverConfig, solve


P5B = AUDIT/'p5b-e2e-route-ab-20261130T235900Z'
P5D = AUDIT/'p5d-autopsy-speedup-yield-20261201T042414140Z'
ARMS = ('raw_start', 'hybrid_analytic_lower', 'curated_clean_start')
P5B_CASES = (('armrest_hand_contact', 'neutral'), ('table_bilateral_palms_neutral', 'neutral'),
             ('sit_shaped', 'short'))
P5D_SLOTS = (Slot('chair_side_panel_arm_dev', 'neutral', 'armrest_double', 0),
             Slot('bench_variant', 'short_slender', 'bench_squat', 0),
             Slot('table_variant', 'tall_robust', 'brace_double', 0))


@dataclass
class ProbeCase:
    id: str
    source: str
    body: object
    cad: object
    raw: tuple
    graph: list
    spec: object
    axes: np.ndarray
    observations: list
    score: object
    provenance: dict
    action: str | None = None


def cases(model, cad_manifest):
    from .solver_core import sample_atlas

    inputs = Inputs()
    archive = _read(P5B/'input-lock.json')['inputs']
    scenes = [_replay_armrest(inputs, ShapeBodyModel(model, NEUTRAL)), *_synthetic(inputs)]
    for path, digest in inputs.hashes.items():
        # P5B bound the masks, camera values and RGB; its new registration
        # provenance files are inputs to the current loader, not P5B artifacts.
        if path.name == 'registration.json' and str(path) not in archive:
            continue
        if archive.get(str(path)) != digest:
            raise ValueError(f'Historical P5B binding mismatch for {path}')
    by_scene = {scene.id: scene for scene in scenes}
    for scene_id, target in P5B_CASES:
        scene = by_scene[scene_id]
        scene_dir = P5B/'cases'/scene_id
        route = scene_dir/target/'A'
        receipt = _read(route/'receipt.json')
        if (receipt['status'] != 'evaluated' or receipt['image_gate'] != 'pass' or
                receipt['evaluated_track_a'] or receipt['evaluated_track_b']):
            raise ValueError(f'Expected an archived eligible Route A failure for {scene_id}/{target}')
        q, t, betas = load_shape_pose(route/'coarse.npz')
        body = ShapeBodyModel(model, betas)
        atlas = sample_atlas(body)
        graph = [dict(e, samples=atlas[e['body_part']].tolist())
                 for e in _read(scene_dir/'image-evidence.json')['inferred_contacts']]
        job = dict(id=scene.id, cad=scene.cad, spec=scene.spec, region=scene.region,
                   reference=scene.reference, score_edges=scene.score_edges)

        def score(scorer, job=job, body=body):
            return _score_inputs(scorer, job, model, body)[0]

        yield ProbeCase(f'{scene_id}__{target}', 'P5B', body, scene.cad, (q, t), graph, scene.spec,
                        np.array([[1., 0., 0.], [0., 0., -1.]]), [], score,
                        dict(route='DWPose WholeBody on synthetic RGB', original_selected=receipt['selected'],
                             original_status=receipt['certificates']['strict_certificate']['status'],
                             original_gate=receipt['candidates'][0]['decision'], source_inputs={
                                 str(path): digest for path, digest in inputs.hashes.items()}, files={
                                 str(p): _sha(p) for p in (route/'coarse.npz', route/'receipt.json',
                                                           scene_dir/'image-evidence.json', P5B/'input-lock.json')}))
    inputs.verify_unchanged()

    old_path, new_path = P5C/'attempts.jsonl', P5D/'batch'/'attempts.jsonl'
    old_lock = _read(P5C/'input-lock.json')
    def records(path):
        with path.open(encoding='utf-8') as stream:
            return {row['id']: row for row in map(json.loads, stream)}

    old, new = records(old_path), records(new_path)
    files = {str(p): _sha(p) for p in (old_path, new_path, P5C/'input-lock.json', P5D/'REPORT.md')}
    metadata = {row['id']: row for row in cad_manifest}
    for slot in P5D_SLOTS:
        first, replay = old[slot.id], new[slot.id]
        if not replay['solver_invoked'] or replay['a']['joint'] or replay['b']['joint']:
            raise ValueError(f'Expected a P5D failure for {slot.id}')
        cad, measured = load_cad(metadata[slot.cad], surface_sha=old_lock['cads'][slot.cad]['surface_sha256'])
        body, atlas = load_body(model, slot.shape)
        q, t, graph, observations, spec = proposal(body, cad, atlas, slot)
        raw = tuple(np.asarray(first[k], dtype=np.float32) for k in ('seed_q', 'seed_t'))
        if (_pose_sha(*raw) != _pose_sha(q, t) or
                _pose_sha(*raw) != replay['original_seed_sha256'] or
                [(e['body_part'], e['surface'], e['role']) for e in graph] !=
                [tuple(r) for r in first['requested_topology']]):
            raise ValueError(f'P5C/P5D pose or graph mismatch for {slot.id}')

        def score(scorer, ident=slot.id, graph=graph):
            return _readings(scorer, ident, graph)

        yield ProbeCase(slot.id, 'P5D', body, cad, raw, graph, spec, AXES, observations, score,
                        dict(route='Original P5C template', files=files, cad=measured,
                             original_gate=first['decision'], p5d_solved_self=replay['blockers']['blocking_self_pairs']),
                        slot.action)


def prepare(case, verifier, output):
    decision = analyze(case.body, case.cad, *case.raw, case.graph, case.spec)
    if not decision.accepted or list(decision.contacts) != case.provenance['original_gate']['contacts']:
        raise ValueError(f'Original boundary contact roles changed for {case.id}: {decision.reasons}')
    started = perf_counter()
    category = (lambda joints: macro_check(case.action, joints)[0]) if case.action else None
    hybrid, curated, curation = starting_poses(case.body, verifier, case.cad, case.spec, case.raw,
                                             case.graph, decision, case.observations, case.axes,
                                             category_check=category)
    folder = output/'cases'/case.id
    folder.mkdir(parents=True)
    poses = {}
    for arm, pose in zip(ARMS, (case.raw, hybrid, curated), strict=True):
        admission = analyze(case.body, case.cad, *pose, case.graph, case.spec)
        poses[arm] = dict(sha256=_pose_sha(*pose), admitted=admission.accepted,
                          same_roles=admission.contacts == decision.contacts, reasons=admission.reasons,
                          edit=pose_edit(case.body, case.raw, pose))
        save_shape_pose(folder/f'{arm}-start.npz', *pose, case.body.betas.numpy())
    _write(folder/'curation.json', curation)
    return decision, dict(poses=poses, curation_rule=curation['selected'], candidate_preparation_s=perf_counter()-started,
                          hybrid_analytic_index=curation['hybrid_analytic_index'], cad_sha256=case.cad.sha256,
                          betas=case.body.betas.numpy(), requested_graph=case.graph,
                          solved_graph=decision.contacts, observations=case.observations, axes=case.axes,
                          provenance=case.provenance)


def measurements(case, verifier, pose, scorer, readings, decision, certificate=None):
    evidence = evaluate(verifier, *pose, case.cad, decision.contacts, scorer=scorer, readings=readings,
                        decision=decision, spec=case.spec, certificate=certificate, anchor=case.raw)
    cert = evidence['strict_certificate']
    vertices, joints = decode(case.body, *pose)
    pairs = cert['self_intersection']['new_pairs']
    depths = face_depths(vertices, case.body.faces, pairs)
    records = _pair_rows(depths, verifier.face_labels)
    margin = measure_fast(vertices, joints, case.cad, decision.contacts)
    macro, shape = macro_check(case.action, joints) if case.action else (True, None)
    motion = pose_edit(case.body, case.raw, pose)
    hits = {face for face, _ in cert['cad']['surface_pairs']}
    hits.update(np.flatnonzero(np.isin(case.body.faces, cert['cad']['inside_body_ids']).any(axis=1)))
    hits.update(face for pair in pairs for face in pair)
    a, b = (evidence[k] for k in ('track_a', 'track_b'))
    gates = dict(cad=cert['cad']['status'] == 'pass', ground=cert['ground_min_mm'] >= -1000*SURFACE_EPS_M,
                 self_intersection=not pairs, support=cert['support']['status'] == 'pass',
                 declared_contact=all(e['status'] == 'pass' for e in cert['contacts']),
                 clearance=evidence['nondeclared_clearance']['passed'],
                 naturalness=cert['checks']['naturalness'] == 'pass',
                 intent=evidence['frozen_research']['intent'] is True and macro)
    return dict(gates=gates, frozen_intent=evidence['frozen_research'], a=a, b=b, motion=motion,
                category_ok=macro, macro=shape, strict_status=cert['status'],
                support_margin=dict(feasible=margin.feasible, eight_direction_lower_mm=margin.mm),
                contacts=cert['contacts'], static=cert['support'], clearance=evidence['nondeclared_clearance'],
                overlap=evidence['overlap'], compensation=evidence['compensation'],
                cad={k: cert['cad'][k] for k in ('status', 'surface_pairs', 'inside_body_vertices', 'inside_cad_vertices')},
                self=dict(pairs=records, max_depth_mm=max(depths.values(), default=0.)),
                ground_min_mm=cert['ground_min_mm'], highlights=sorted(hits)), vertices


def run(case, verifier, decision, locked, output, scorer):
    folder = output/'cases'/case.id
    readings = case.score(scorer)
    observations = tuple(dict(o, confidence=o.get('confidence', 1.)*decision.posture_weight)
                         if o['segment'] in {'torso', 'left_thigh', 'right_thigh'} else o
                         for o in case.observations)
    results, panels = {}, []
    for arm in ARMS:
        q, t, betas = load_shape_pose(folder/f'{arm}-start.npz')
        admission = locked['poses'][arm]
        if _pose_sha(q, t) != admission['sha256'] or not np.array_equal(betas, case.body.betas.numpy()):
            raise ValueError(f'Prepared starting pose changed for {case.id}/{arm}')
        result = solve(case.body, verifier, case.cad, [], {}, case.axes, starting_pose=(q, t),
                       known_contacts=decision.contacts, config=SolverConfig(max_starts=1, max_iterations=ITERATIONS),
                       joint_refinement=JointRefinement(CASE_SECONDS, observations, decision.unlocked_joints))
        final = result['solutions'][0] if result['solutions'] else result['diagnostic']
        start, v0 = measurements(case, verifier, (q, t), scorer, readings, decision)
        terminal, v1 = measurements(case, verifier, (final.q, final.t), scorer, readings, decision, final.report)
        valid = admission['admitted'] and admission['same_roles'] and admission['edit']['accepted']
        if arm == 'hybrid_analytic_lower' and locked['hybrid_analytic_index'] is None:
            valid = False
        passed = {track: bool(terminal[track]['intent']['joint'] and terminal['category_ok'] and valid)
                  for track in ('a', 'b')}
        save_shape_pose(folder/f'{arm}-final.npz', final.q, final.t, betas)
        results[arm] = dict(start=start, terminal=terminal, paired_start_valid=valid, qualified=passed,
                            timing=result['timing'], search=result['joint_search'], final_sha256=_pose_sha(final.q, final.t))
        panels.extend((arm, stage, evidence, vertices[case.body.faces]) for stage, evidence, vertices in
                      (('start', start, v0), ('final', terminal, v1)))
        print(f'{case.id} {arm} A/B {int(passed["a"])}/{int(passed["b"])} '
              f'{result["timing"]["search_s"]:.2f}s', flush=True)
    _write(folder/'results.json', dict(id=case.id, source=case.source, arms=results))
    board(case, panels, folder/'comparison.jpg')
    return dict(id=case.id, source=case.source, arms=results)


def board(case, panels, path):
    frames = family_frames({(case.id, case.id): [SimpleNamespace(body=m) for _, _, _, m in panels]},
                           {case.id: {'triangles': case.cad.triangles}}, tuple(CAMERAS))[case.id]
    width, height = PANEL_SIZE
    left, gap, header = 275, 10, 70
    image = Image.new('RGB', (left+3*width+4*gap, header+len(panels)*(height+gap)), '#ecf0f4')
    draw = ImageDraw.Draw(image)
    draw.text((gap, 6), case.id, fill='#102635', font=font(20, bold=True))
    for i, view in enumerate(CAMERAS):
        draw.text((left+gap+i*(width+gap), 39), view.title(), fill='#102635', font=font(15))
    for row, (arm, stage, evidence, mesh) in enumerate(panels):
        y = header+row*(height+gap)
        for i, view in enumerate(CAMERAS):
            panel = raster(mesh, case.cad.triangles, frames[view], evidence['highlights'], [.30, .59, .78])
            image.paste(panel, (left+gap+i*(width+gap), y))
        label = (f'{arm}\n{stage}\nCAD pairs {len(evidence["cad"]["surface_pairs"])}\n'
                 f'Self pairs {len(evidence["self"]["pairs"])}\n'
                 f'LP {evidence["static"]["status"]}\n'
                 f'A/B joint {int(evidence["a"]["intent"]["joint"])}/{int(evidence["b"]["intent"]["joint"])}')
        draw.multiline_text((gap, y+12), label, fill='#102635', font=font(14), spacing=6)
    image.save(path, quality=92)


def _display(status):
    return '✓' if status is True else '✗' if status is False else str(status)


def product_failure_gates(end, contacts):
    """Attribute failure using the gates of the same track as the decision."""
    if end['b']['physical']:
        return set()
    failures = {k for k in ('ground', 'self_intersection', 'clearance', 'naturalness') if not end['gates'][k]}
    if end['overlap']['status'] != 'pass':
        failures.add('cad_outside_product_allowance')
    product_contacts = _recovered_rows(end['contacts'], contacts, end['overlap'])
    if not product_contacts or any(edge['status'] != 'pass' for edge in product_contacts):
        failures.add('declared_contact')
    if not end['b']['support']['passed']:
        failures.add('product_support')
    if end['compensation'] is not None and not end['compensation']['passed']:
        failures.add('compensation')
    return failures


def report(rows, output, lock, elapsed):
    comparisons = []
    totals = {arm: Counter() for arm in ARMS}
    lines = ['# P5E · 起姿杠杆配对探针', '', '## 实验锁', '',
             '六案、每案三臂，共 18 次 `solver.solve`；每臂 1 起点 / 8 轮 / 30 秒软预算。',
             'P5B 三例来自已过图像门的 DWPose 合成 RGB 读图，P5D 三例来自模板复跑后的残余失败。',
             'P5B 扶手椅的历史图像门使用合成参考人体遮挡掩膜。该案通过图像门的结果仅适用于该合成诊断。',
             '模板 raw 使用 P5C 原始起姿，P5D 用于筛选失败；每案各臂冻结原准入后的接触图和同一后端。',
             '规则化起姿只看原 CAD、目标人体与输入接触图。冻结意图与参考动作只用于评估动作保持。',
             '混合臂使用首个保住接触角色及输入动作方向的解析下肢。准备阶段的规则枚举和几何检查单列计时。',
             '按 raw、hybrid、curated 顺序串行求解，同案后两臂可复用计算缓存。耗时是实测墙时，不能当作起姿自身的速度因果估计。',
             '表中的「可比」要求起姿通过同一漏斗、接触角色一致，且躯干/上肢粗方向在预注册范围内。',
             f'输入与裁决规则锁 `input-lock.json` SHA-256 `{_sha(output/"input-lock.json")}`。',
             '', '## 逐案逐门', '',
             'CAD 列为三角面对 / 人体内点 / CAD 内点；人体自交为阻断对数 / 最大局部深度。',
             '承重为原证书静力状态及八向保守裕量；未建立静力时标为 —。意图列独立于物理。',
             'A/B 列依次为物理、联合、可比联合。入场证据和逐对原网格面索引均保存在每案 JSON。', '',
             '| 案例 | 臂 | 可比 | CAD | 自交 (对/mm，前三部位) | 静力 / mm | 声明接触通过 | 非声明净空 mm / 通过 | 冻结意图 / 动作族 | A | B | 求解 s |',
             '|---|---|---|---|---|---|---|---|---|---|---|---:|']
    for row in rows:
        arms = row['arms']
        case_lock = lock['cases'][row['id']]
        hashes = {arm: item['sha256'] for arm, item in case_lock['poses'].items()}
        recurring = set.intersection(*(product_failure_gates(item['terminal'], case_lock['solved_graph'])
                                       for item in arms.values()))
        curated_start = arms[ARMS[2]]['start']
        near_clean = (curated_start['gates']['cad'] and curated_start['gates']['ground'] and
                      len(curated_start['self']['pairs']) <= 5 and curated_start['self']['max_depth_mm'] <= 1.)
        distinct = dict(hybrid=hashes[ARMS[1]] != hashes[ARMS[0]],
                        curated=hashes[ARMS[2]] not in (hashes[ARMS[0]], hashes[ARMS[1]]))
        comparisons.append(dict(id=row['id'], source=row['source'], raw=arms[ARMS[0]]['qualified']['b'],
                                hybrid=arms[ARMS[1]]['qualified']['b'], curated=arms[ARMS[2]]['qualified']['b'],
                                persistent_gates=sorted(recurring) if near_clean and distinct['curated'] else [],
                                recurring_gates=sorted(recurring), curated_near_clean=near_clean,
                                distinct=distinct))
        for arm, data in arms.items():
            end = data['terminal']
            regions = Counter(r['region'] for r in end['self']['pairs'])
            labels = ', '.join(f'{part} {count}' for part, count in regions.most_common(3)) or '—'
            cad = end['cad']
            contacts = end['contacts']
            clearance = end['clearance']
            margin = end['support_margin']['eight_direction_lower_mm']
            def track(key):
                return '/'.join(_display(x) for x in (end[key]['physical'], end[key]['intent']['joint'], data['qualified'][key]))
            def number(value):
                return '—' if value is None else f'{value:.2f}'
            lines.append(f'| `{row["id"]}` | `{arm}` | {_display(data["paired_start_valid"])} | '
                         f'{len(cad["surface_pairs"])}/{cad["inside_body_vertices"]}/{cad["inside_cad_vertices"]} | '
                         f'{len(end["self"]["pairs"])}/{end["self"]["max_depth_mm"]:.3f}, {labels} | '
                         f'{end["static"]["status"]} / {number(margin)} | '
                         f'{sum(e["status"]=="pass" for e in contacts)}/{len(contacts)} | '
                         f'{number(clearance["minimum_mm"])} / {_display(clearance["passed"])} | '
                         f'{_display(end["frozen_intent"]["intent"])} / {_display(end["category_ok"])} | '
                         f'{track("a")} | {track("b")} | {data["timing"]["elapsed_s"]:.2f} |')
            totals[arm].update({'a': data['qualified']['a'], 'b': data['qualified']['b'],
                                'physical_a': end['a']['physical'], 'physical_b': end['b']['physical'],
                                'timeouts': data['search']['timed_out']})
    ruling = verdict(comparisons)
    lines += ['', '## 裁决', '', '| 起姿臂 | A/B 物理 | A/B 可比联合 | 超时 | 求解 P50 秒 |', '|---|---:|---:|---:|---:|']
    for arm, counts in totals.items():
        seconds = median(r['arms'][arm]['timing']['elapsed_s'] for r in rows)
        lines.append(f'| `{arm}` | {counts["physical_a"]}/6 · {counts["physical_b"]}/6 | '
                     f'{counts["a"]}/6 · {counts["b"]}/6 | {counts["timeouts"]}/6 | {seconds:.2f} |')
    conclusions = dict(prefer_deterministic_hybrid='混合起姿新增救回达到多数。优先开发确定性混合入口。',
                       initialization_gap='规则化改良在两种来源均产生新增完整通过。起姿是值得独立开发的杠杆。',
                       persistent_physical_gates='几何已近清洁的起姿仍遭同类门阻断。继续定向诊断后端，训练保持暂停。',
                       inconclusive='本轮没有触发方向门槛。规则化臂未提供足够的成功见证来辨别起姿与后端上限，训练保持暂停。')
    lines += ['', conclusions[ruling], '',
              f'规则化起姿达到预登记近清洁条件 {sum(r["curated_near_clean"] for r in comparisons)}/6。',
              f'六案起姿准备耗时共 {sum(c["candidate_preparation_s"] for c in lock["cases"].values()):.1f} 秒。',
              '近清洁仅为原因诊断，所有交付仍必须经过原证书、产品轨和冻结评分。', '',
              '起姿哈希相同的臂保留在 18 次实测账内，仅作为同起点复跑，不计为新起姿的收益或持续阻断证据。', '',
              '| 案例 | 规则化起姿 | 混合/规则起点独立 | 近清洁 | B 轨三臂共同物理阻断 | 三视角 |',
              '|---|---|---|---|---|---|']
    for row in comparisons:
        ident = row['id']
        lines.append(f'| `{ident}` | `{lock["cases"][ident]["curation_rule"]}` | '
                     f'{_display(row["distinct"]["hybrid"])}/{_display(row["distinct"]["curated"])} | '
                     f'{_display(row["curated_near_clean"])} | {", ".join(row["recurring_gates"]) or "—"} | '
                     f'[图板](cases/{ident}/comparison.jpg) |')
    lines += ['', f'整轮墙时 {elapsed:.1f} 秒。实验代码未训练、未下载、未调用外部 API。', '',
              f'复跑命令使用全新审计目录 `{lock["command"]}`。', '']
    (output/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    _write(output/'summary.json', dict(verdict=ruling, totals=totals, comparisons=comparisons, elapsed_s=elapsed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.parent != AUDIT.resolve() or not output.name.startswith('p5e-starting-pose-lever-probe-'):
        parser.error('Use a fresh P5E local audit directory.')
    configure_threads()
    started = perf_counter()
    model, manifest, model_receipt = load_inputs()
    scorer, scorer_receipt = _load_scorer()
    output.mkdir()
    lock = dict(base=check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), model=model_receipt,
                source_sha256={p.name: _sha(p) for p in (Path(__file__), Path(__file__).with_name('p5e_starts.py'),
                                                        Path(__file__).with_name('solver.py'))},
                scorer=scorer_receipt, starts=1, iterations=ITERATIONS, seconds=CASE_SECONDS, calls=18,
                action_bounds_deg=dict(torso=TORSO_LIMIT_DEG, arm_links=ARM_LIMIT_DEG),
                decisions=dict(track='product joint and comparable seed', hybrid_new=4, curated_new=2,
                               curated_requires_both_sources=True, persistent_near_clean=2,
                               identical_starts_are_repeat_controls=True,
                               near_clean='zero CAD and ground pass, <=5 self pairs with depth <=1 mm'),
                command=list2cmdline([sys.executable, '-B', '-m', 'interaction_generation.p5e_probe',
                                      '--output', str(output.parent/f'{output.name}-replay')]), cases={})
    ready = []
    for case in cases(model, manifest):
        verifier = StaticVerifier(case.body, **OPTIONS)
        decision, entry = prepare(case, verifier, output)
        lock['cases'][case.id] = entry
        ready.append((case, verifier, decision, entry))
        print(f'Locked candidate poses {case.id}', flush=True)
    if len(ready)*len(ARMS) != lock['calls']:
        raise ValueError('Wrong registered solve count')
    _write(output/'input-lock.json', lock)
    rows = [run(*item, output, scorer) for item in ready]
    report(rows, output, lock, perf_counter()-started)


if __name__ == '__main__':
    main()
