"""Report the locked ladder, strict recoveries and visually reviewable batch representatives."""

from collections import Counter
from statistics import median
from subprocess import list2cmdline
from types import SimpleNamespace

import numpy as np

from .acceptance import StaticVerifier
from .boundary_funnel import decode
from .geometry import SURFACE_EPS_M
from .p4_stage2_pilot import _read, _sha, _write
from .p5c_batch_yield import OPTIONS, load_body, load_cad
from .p5c_proposals import SHAPES
from .p5c_review import _board
from .p5e_probe import board
from .p5f2_controls import NAMES
from .semantic_dedup import PoseEntry, deduplicate


def _eligible(row, track):
    return row[track]['joint'] and row['category_ok']


def _old_outcome(row):
    marker = row.get('search',{}).get('steady_stop')
    if row.get('certificate')=='pass':
        if marker=='input' and not row['search']['accepted_steps']:
            return 'direct'
        if marker=='recovered' and row['search']['accepted_steps']>0:
            return 'legacy_recovered'
        return 'other_pass'
    return 'failed'


def _track_counts(groups, track):
    return tuple(sum(getter(g[track]) for g in groups.values()) for getter in
                  (lambda r:r['physical'],lambda r:r['joint'],lambda r:r['eligible'],lambda r:len(r['kept'])))


def _control_text(output, choice):
    p4 = _read(output/'controls/p4.json')
    p5e = _read(output/'controls/p5e.json')
    lines = ['## P4 八案等价与保护', '',
             'OFF 与 `ced7010` 比较整条已接纳姿态数组的字节、逐步决策与去掉计时字段的完整冻结证书。'
             'ON 同时检查既有末端物理证书、冻结意图，以及已认证起姿的零步返回。两把开发椅均按关闭回退执行。', '',
             '| 阶梯 | OFF 逐字节 | ON 保护通过 | 严格证书通过 |', '|---|---:|---:|---:|']
    for i,name in enumerate(NAMES):
        exact = f'{sum(r["exact"] for r in p4)}/8' if not i else '—'
        lines.append(f'| `{name}` | {exact} | {sum(r["guards"][i] for r in p4)}/8 | '
                     f'{sum(r["ladder"][name]["strict"]=="pass" for r in p4)}/8 |')
    lines += ['', '## P5E 六案阶梯消融', '',
              '每案固定 P5E 的 `raw_start`、接触图、1 起点／8 轮／30 s 软预算。'
              '将 DWPose 合成 RGB 与模板残余失败分开。净贡献对比相邻有效配置，样本只用于本轮锁定开关。', '',
              '| 来源 | 阶梯 | 零接纳 | CAD / 自交深度总和 mm | A / B 联合 | 严格恢复 | 预算停止 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for source in ('P5B','P5D'):
        cohort = [r for r in p5e if r['source']==source]
        for name in NAMES:
            rows = [r['ladder'][name] for r in cohort]
            lines.append(f'| {"DWPose 合成 RGB" if source=="P5B" else "几何模板"} | `{name}` | '
                         f'{sum(not r["steps"] for r in rows)}/3 | '
                         f'{sum(r["cad_depth_mm"] for r in rows):.2f} / {sum(r["self_depth_mm"] for r in rows):.2f} | '
                         f'{sum(r["a"] for r in rows)} / {sum(r["b"] for r in rows)} | '
                         f'{sum(r["outcome"]=="recovered" for r in rows)} | {sum(r["timed_out"] for r in rows)} |')
    lines += ['', '| 案例 | 阶梯 | 接纳步 | CAD 深度 mm | 自交深度 mm | 接触欠量 mm | A/B | 预算退出 |',
              '|---|---|---:|---:|---:|---:|---:|---|']
    for case in p5e:
        for name in NAMES:
            r = case['ladder'][name]
            lines.append(f'| `{case["id"]}` | `{name}` | {r["steps"]} | {r["cad_depth_mm"]:.2f} | '
                         f'{r["self_depth_mm"]:.2f} | {r["contact_debt_mm"]:.2f} | '
                         f'{int(r["a"])}/{int(r["b"])} | {r["timed_out"]} |')
    active = [k for k,v in choice['options'].items() if v]
    witnessed = sum(bool(entry['restored_active']) for case in p5e for rung in case['ladder'].values()
                    for entry in rung['search'].get('witness_strata', []))
    lines += ['', f'见证分层共在 {witnessed} 次重建中恢复旧截断遗漏的活跃解剖对。',
              f'根据预写排序锁定 `{choice["selected"]}`。启用 `{active}`。'
              '384 起点矩阵只读取此配置。'
              '可选落位校准未叠加，全部 384 起姿沿用 P5D 字节，便于归因后端贡献。', '',
              '[P4 账本](controls/p4.json) · [P5E 账本](controls/p5e.json) · [配置锁](configuration.lock.json)']
    return lines


def _new_groups(rows, old, by_group, previous):
    now_set, old_set = ({r['id']:r for r in xs} for xs in (rows,old))
    result = {}
    for group, metrics in by_group.items():
        tracks = {}
        for track in ('a','b'):
            # Put previously certified representatives first, then measure remaining semantic novelty.
            entries = []
            for prefix, source, kept in (('old:',old_set,previous[group][track]['kept']),
                                         ('new:',now_set,metrics[track]['kept'])):
                entries.extend(PoseEntry(prefix+k,source[k]['joints'],tuple(map(tuple,source[k]['topology'])),
                                         source[k]['space']) for k in kept)
            kept = [k.removeprefix('new:') for k in deduplicate(entries)['kept'] if k.startswith('new:')]
            tracks[track] = dict(kept=kept, representative=metrics[track]['representative'])
        result[group] = tracks
    return result


def _panels(verifier,cad,row):
    graph = row['decision']['contacts']
    parts = []
    for phase, q, t in (('before','seed_q','seed_t'),('after','q','t')):
        q,t = np.asarray(row[q],dtype=np.float32),np.asarray(row[t],dtype=np.float32)
        proof = verifier.evaluate(q,t,cad,graph)
        vertices,_ = decode(verifier.body,q,t)
        highlights = {face for face,_ in proof['cad']['surface_pairs']}
        highlights.update(face for pair in proof['self_intersection']['new_pairs'] for face in pair)
        evidence = dict(cad=proof['cad'],self=dict(pairs=proof['self_intersection']['new_pairs']),static=proof['support'],
                        highlights=sorted(highlights),
                        **{a:dict(intent=dict(joint=phase=='after' and row[a]['joint'])) for a in ('a','b')})
        parts.append(('P5F-2',phase,evidence,vertices[verifier.body.faces]))
    return parts


def _reviews(folder, manifest, rows, old_d, model, items, by_group, old_groups):
    new = _new_groups(rows,old_d,by_group,old_groups)
    fresh = folder/'new'
    for path in (folder/'boards',folder/'poses',fresh/'boards',fresh/'poses',folder/'recovered'):
        path.mkdir(parents=True,exist_ok=True)
    start = {r['id']:r for r in rows}
    body = {shape:load_body(model,shape)[0] for shape in SHAPES}
    checks = {}
    index = {}
    for item in items:
        cad_id = item['id']
        cad,_ = load_cad(item,surface_sha=manifest['cads'][cad_id]['surface_sha256'])
        full = _board(folder,cad_id,cad,start,by_group,body,experiment='P5F-2')
        novel = _board(fresh,cad_id,cad,start,new,body,experiment='P5F-2 novel vs P5D')
        recovered = []
        for row in rows:
            if row['cad']!=cad_id or row['outcome']!='recovered':
                continue
            shape = row['shape']
            if shape not in checks:
                checks[shape] = StaticVerifier(body[shape],**OPTIONS)
            path = folder/'recovered'/f'{row["id"]}.jpg'
            board(SimpleNamespace(id=row['id'],cad=cad),_panels(checks[shape],cad,row),path)
            recovered.append(str(path.relative_to(folder).as_posix()))
        index[cad_id] = dict(all=full,novel=novel,recovered=recovered)
    _write(folder/'review-index.json',index)
    return index, new


def _residual(rows):
    failed = Counter()
    for row in rows:
        if not row['solver_invoked'] or row['certificate']=='pass':
            continue
        proof = row['blockers']
        gates = dict(cad=any((row['strict_cad_pairs'],proof['inside_body_vertices'],proof['inside_cad_vertices'])),
                     self_intersection=proof['blocking_self_pairs']>0,ground=proof['ground_min_mm'] < -1000*SURFACE_EPS_M)
        if row['checks']['geometry']!='pass' and not any(gates.values()):
            gates['geometry_unclassified'] = True
        gates.update((k,v!='pass') for k,v in row['checks'].items() if k!='geometry')
        failed.update(k for k,v in gates.items() if v)
    return failed


def _feasibility(rows,receipt):
    from .p5f2_batch import F1_DECISION

    lines = ['### 严格规范边界', '', f'P5F-1 裁决 SHA-256 `{receipt["sha256"]}`。',
             '同动作、同声明接触范围的严格证书可见证非空。两轮均未见证的目标仍为未知。', '',
             '| 目标 | P5F-1 见证 | P5F-2 同范围见证 |', '|---|---:|---:|']
    for item in receipt['existence']:
        cad,shape,action = item['target']
        record = _read(F1_DECISION.parent/'existence'/f'{cad}__{shape}__{action}__00'/'results.json')
        witnessed = []
        for row in rows:
            if ((row['cad'],row['shape'],row['action'])!=(cad,shape,action) or row.get('certificate')!='pass' or
                    not row['category_ok'] or list(row['decision']['contacts'])!=record['contact_graph']):
                continue
            lean, knees = (row['macro'][key] for key in ('forward_lean_deg','knee_flex_deg'))
            if action=='brace_double' and not (15.<=lean<=70. and max(knees)<=75.):
                continue
            if action in ('sit','armrest_double') and not (abs(lean)<=45. and min(knees)>=35.):
                continue
            witnessed.append(row['id'])
        lines.append(f'| `{cad}/{shape}/{action}` | {len(item["witnesses"])} | {len(witnessed)} |')
    return lines


def write_batch_report(output,manifest,rows,old_c,old_d,model,items,by_group,totals):
    from .p5f2_batch import groups

    choice = manifest['p5f']
    folder = output/'batch'
    historic = [('P5C',old_c,groups(old_c)),('P5D',old_d,groups(old_d))]
    lines = ['# P5F-2 · 隔离试步开关与锁定批读数', '', *_control_text(output,choice), '',
             '## 一次性 384 起点读数', '',
             '四件家具、三种体型、种子 1103、1 起点／8 轮／30 s 软预算均与归档一致。'
             '逐项比对 P5D 的起姿哈希、漏斗准入和绑定接触图。',
             '严格直过须入场及最终证书均为 pass 且零接纳步。严格恢复须 `initial_cert=fail`、'
             '`accepted_steps>0`、`final_cert=pass`。历史恢复按原 `steady_stop` 收据另标。', '',
             '| 矩阵 | A 物理/联合/动作/去重 | B 物理/联合/动作/去重 | 严格直过 | 严格恢复 | 预算退出/调用 | 单案中位 s |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, cohort, columns in [*historic,('P5F-2',rows,by_group)]:
        c = Counter(r['outcome'] if name=='P5F-2' else _old_outcome(r) for r in cohort)
        ran = [r for r in cohort if r['solver_invoked']]
        rates = [r['solver_s'] for r in ran]
        lines.append(f'| {name} | {" / ".join(map(str,_track_counts(columns,"a")))} | '
                     f'{" / ".join(map(str,_track_counts(columns,"b")))} | {c["direct"]} | '
                     f'{c["recovered"] if name=="P5F-2" else str(c["legacy_recovered"])+"（旧收据）"} | '
                     f'{sum(r["search"]["timed_out"] for r in ran)}/{len(ran)} | {median(rates):.2f} |')
    lines += ['', '| 矩阵 | 轨道 | 动作联合总通过 | 严格直过 | 严格恢复 | 其他 |', '|---|---|---:|---:|---:|---:|']
    for name, cohort, _ in [*historic,('P5F-2',rows,by_group)]:
        for track in ('a','b'):
            members = [r for r in cohort if _eligible(r,track)]
            cls = Counter(r['outcome'] if name=='P5F-2' else _old_outcome(r) for r in members)
            direct, recovered = cls['direct'], cls['recovered']+cls['legacy_recovered']
            denom = len(members)
            fmt = lambda count: f'{count}/{denom} ({count/denom:.1%})' if denom else '—'
            legacy = '（旧收据）' if name!='P5F-2' and recovered else ''
            lines.append(f'| {name} | {track.upper()} | {denom} | {fmt(direct)} | {fmt(recovered)}{legacy} | {denom-direct-recovered} |')
    recovered_total = totals['outcomes']['recovered']
    direct = totals['outcomes']['direct']
    strict_pass = sum(r.get('certificate')=='pass' for r in rows)
    lines += ['', f'调用 {totals["calls"]}，漏斗拦截 {totals["blocked"]}，批量墙时 {totals["measured_batch_wall_s"]:.1f} s。'
              f'严格通过 {strict_pass}。零步直过 {direct}/{strict_pass or 1}，迭代恢复 {recovered_total}/{strict_pass or 1}，'
              f'其余严格通过口径 {totals["outcomes"]["other_pass"]}。', '',
              '| 家具/体型 | P5D A/B 动作联合 | P5F-2 A/B 动作联合 | 去重 A/B | 严格直过 / 恢复 | 阻断门计数 |',
              '|---|---:|---:|---:|---:|---|']
    prev = historic[1][2]
    for key,g in by_group.items():
        cohort = [r for r in rows if f'{r["cad"]}/{r["shape"]}'==key]
        counts = Counter(r['outcome'] for r in cohort)
        lines.append(f'| `{key}` | {prev[key]["a"]["eligible"]}/{prev[key]["b"]["eligible"]} | '
                     f'{g["a"]["eligible"]}/{g["b"]["eligible"]} | {len(g["a"]["kept"])}/{len(g["b"]["kept"])} | '
                     f'{counts["direct"]}/{counts["recovered"]} | {dict(_residual(cohort))} |')
    transitions = {}
    for track in ('a','b'):
        before = {r['id'] for r in old_d if _eligible(r,track)}
        after = {r['id'] for r in rows if _eligible(r,track)}
        transitions[track] = dict(gained=sorted(after-before),lost=sorted(before-after),both=sorted(after&before))
    _write(folder/'paired-changes.json',transitions)
    lines += ['', *_feasibility(rows,manifest['feasibility_p5f1']), '',
              f'相对 P5D，A 新增/丢失 {len(transitions["a"]["gained"])}/{len(transitions["a"]["lost"])}，'
              f'B 新增/丢失 {len(transitions["b"]["gained"])}/{len(transitions["b"]["lost"])}。'
              '跨轮次语义新增按冻结去重器与归档代表联合比较。', '',
              '## 三视角、数据与复现', '',
              f'[384 输入锁](batch/input-lock.json) · [逐起点账本](batch/attempts.jsonl) · '
              '[批结果](batch/summary.json) · [增减清单](batch/paired-changes.json) · [图板索引](batch/review-index.json)', '',
              f'配置锁 SHA-256 `{_sha(output/"configuration.lock.json")}`。', '',
              f'`{list2cmdline(manifest["command"])}`', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    index, novel = _reviews(folder,manifest,rows,old_d,model,items,by_group,prev)
    for name, part in index.items():
        candidates = sum(len(g['b']['kept']) for k,g in novel.items() if k.startswith(name+'/'))
        lines.append(f'- `{name}` [全部代表](batch/{part["all"]["board"]}) · '
                     f'[新增代表图板](batch/new/{part["novel"]["board"]}) · B 跨轮语义新增 {candidates}。')
        lines.extend(f'  - [恢复前后图板](batch/{path})' for path in part['recovered'])
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
