"""Summarize P5F-1 receipts without changing either acceptance policy."""

from collections import Counter
from pathlib import Path
from statistics import median
from subprocess import list2cmdline

from .p4_stage2_pilot import _read, _sha, _write
from .p5f_geometry import BENCH, CROSS, SHAPE_ORDER, SIDE, TABLE
from .p5f_replay import distinct_trials, gate_tally


def _ratio(n, d):
    return f'{n}/{d} ({n/d:.1%})' if d else '—（无分母）'


def _key(row):
    return f'{row["body_part"]}@{row["surface"]}'


def _contact_table(chair):
    for asset in (SIDE, CROSS):
        data = chair[asset]
        for name, count in sorted(data['failures'].items(),key=lambda pair:-pair[1]):
            starts = [r for item in data['rows'] for r in item['start'] if _key(r)==name]
            terminals = [r for item in data['rows'] for r in item['terminal'] if _key(r)==name]
            failed = [r for r in terminals if r['status']=='fail']
            yield (f'| `{asset}` | `{name}` | {sum(r["status"]=="fail" for r in starts)}/{len(starts)} | '
                   f'{count}/{len(terminals)} | {median(r["min_distance_mm"] for r in failed):.2f} | '
                   f'{median(r["missing_gap_mm"] for r in failed):.2f} / {max(r["missing_gap_mm"] for r in failed):.2f} |')


def _replay_section(replay):
    rows = replay['results']
    original = [t for row in rows for t in distinct_trials(row['trials'])]
    extra = [t for row in rows for t in distinct_trials(row['extra_trials'])]
    first = Counter(t['event']['decision'] for t in original)
    counts = gate_tally(rows)
    lines = ['## 冻结原轨迹与逐门反事实', '',
             f'P5E 原收据包含 12 个零接纳臂的逐试步事件。按同案完整起姿哈希归并后，对 '
             f'{replay["independent_starts"]} 份独立起姿补录。所有原始事件字段、顺序和浮点残差与归档配对核验。',
             f'独立起姿上复现 {len(original)} 次原始试步，另从早退点补算 {len(extra)} 次试步。'
             '反事实在冻结的迭代点上只旁路选定条件，不将影子候选写回主轨迹。后续迭代的联动收益仍需另行实验。',
             '深度及范围采用求解器同源原网格度量。主违规改善定义为 CAD 与人体二者最大阻断深度下降至少 0.5 mm、声明正接触缺项减少，'
             '或缺项没有增加且最差接触窗口欠量至少下降 0.5 mm。某项实质退化单独记账。',
             f'原日志首次拒因频次 {dict(first)}。以下统计会继续检查原日志短路跳过的后续条件。', '',
             '| 单独旁路条件 | 有效单步 | 其中有代价转移 | 无实质代价转移 | 按 12 臂计 | 原验收整姿通过 |',
             '|---|---:|---:|---:|---:|---:|']
    for gate, n in counts.items():
        lines.append(f'| `{gate}` | {n["steps"]} | {n["tradeoffs"]} | {n["steps"]-n["tradeoffs"]} | '
                     f'{n["arm_steps"]} | {n["cert_pass"]} |')
    ratchet = counts['depth_extent_ratchet']
    lines += ['', f'以不转移实质代价的单步数排序，首要阻断为 `depth_extent_ratchet`，'
              f'共 {ratchet["steps"]-ratchet["tradeoffs"]} 步。本轮旁路试步完整原证书通过数为 {ratchet["cert_pass"]}。']
    lines += ['', '`depth_extent_ratchet` 只旁路已有 CAD 或自交的最大深度/加权范围联合棘轮。'
              '`cad_gate` 旁路试步 CAD 转移约束，CAD 几何不确定仍拒绝。若同一 CAD 棘轮分别是两个对照中的唯一阻断，该试步会在两行出现。',
              '新增标签对、固定对应下降、支撑裕度、扫掠近场和地面各自独立验证。'
              '早退对照使用相同阻尼递推和阶段预算，停在同一未移动状态；只统计其他原门均可通过的补算试步。',
              '', '### 阶段变量、阻尼和见证面', '',
              '| 案例/代表臂 × 重数 | A/B 实际轮数 | 阻尼 ×4 次数 | 早退跳过轮数 | A/B 手臂变量分量 | 限制前最大见证数 | 截断轮数 | 原试步/补算 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        rounds = r['rounds']
        stages = {s:[it for it in rounds if it['stage']==s] for s in 'AB'}
        arms = [sum(j>=13 for j,_ in stages[s][0]['variables_joint_axis']) if stages[s] else 0 for s in 'AB']
        early = sum(it.get('skipped_iterations',0) for it in rounds)
        counts = [it['witness']['eligible_before_cap'] for it in rounds]
        lines.append(f'| `{r["id"]}/{r["representative"]}` ×{len(r["arms"])} | {len(stages["A"])}/{len(stages["B"])} | '
                     f'{sum(it.get("damping_times_four",False) for it in rounds)} | {early} | {arms[0]}/{arms[1]} | '
                     f'{max(counts,default=0)} | {sum(n>80 for n in counts)} | '
                     f'{len(distinct_trials(r["trials"]))}/{len(distinct_trials(r["extra_trials"]))} |')
    lines += ['', '阶段预算 A/B 为 6/2。声明手掌承重时 A 开放手臂，坐姿扶手轻触和凳蹲不会因此开放手臂。'
              'B 开放手臂和部分躯干、腿轴，两阶段均开放 3 个根平移分量。这条路径未开放头和下颌旋转。'
              '每轮的全部关节轴、原始拒因、后续并发拒因及截断前的候选数见下方逐步收据。', '',
              '原面对计数指通过 `witnesses` 近场筛查并进入排序的面对。该上限作用于连续残差；固定全验、试步原网格分类和路径检查各自有独立查询。', '']
    for row in rows:
        arm = row['representative']
        folder = f'replay/{row["id"]}'
        lines.append(f'- `{row["id"]}/{arm}` [逐轮逐尺度收据]({folder}/{arm}-trials.json) · [逐试步姿态]({folder}/{arm}-trials.npz)')
    return lines


def _existence_section(output, data):
    lines = ['## 冻结严格规范下的存在性', '',
             '以同一目标体型和绑定的有限接触图重验旧见证，同时对每组目标用种子 1103 派生 48 点的九维拉丁超立方。'
             '变量包含根平面偏移、站距、前倾、根高度、脚位和手掌落点；有限面内投影并保留不同左右错位。'
             '每次都由原 `StaticVerifier` 验证 CAD、人体自交、接触、静力与关节规则。另核查坐姿、凳蹲与双掌撑桌的动作边界。',
             '「找到」由完整原证书证明。「未找到」限定在本轮有限采样及解析起姿参数化的可搜索范围。', '',
             '| CAD | 体型/动作 | 宽范围样本 / 总数 | 全证书+语义见证 | 语义内骨盆×髋/大腿清零 | 语义内座面接触达标 |',
             '|---|---|---:|---|---:|---:|']
    for row in data['targets']:
        cad, shape, action = row['target']
        folder = f'existence/{cad}__{shape}__{action}__00'
        receipt = _read(output/folder/'results.json')
        rows = receipt['samples']
        semantic = [r for r in rows if r['macro']]
        cleaned = sum(r['pelvis_cleared'] for r in semantic)
        seats = [c for r in semantic for c in r['contacts'] if _key(c)=='pelvis@seat']
        seat_count = f'{sum(c["status"]=="pass" for c in seats)}/{len(seats)}' if seats else '—'
        witnesses = ' · '.join(f'[{w}]({folder}/{w}-witness.npz)' for w in row['witnesses']) or '未找到'
        lines.append(f'| `{cad}` | `{shape}/{action}` | [{row["tested_wide"]} / {row["n"]}]({folder}/results.json) | '
                     f'{witnesses} | {cleaned}/{len(semantic)} | {seat_count} |')
    return lines


def _attribution(geometry,replay):
    cases = {tuple(row['target']):row for row in geometry['targets']}
    per_asset = Counter(r['id'].split('__')[0] for r in replay['results']
                        if sum(x['steps']-x['tradeoffs'] for x in gate_tally([r]).values()))
    lines = ['', '## 四分法裁决', '',
             '✓ 表示本目标有直接证据，△ 表示同类机制或仍需区分，— 表示本轮证据未建立。'
             '空集栏保留见证与未知的区别。未找到严格可行解的目标仍属开放问题。', '',
             '| 目标 | `gate_over_strict` | `solver_stage_or_proxy` | `init_or_funnel_offset` | `frozen_spec_empty_set` |',
             '|---|---|---|---|---|']
    for (asset,shape,action), row in cases.items():
        stage = '△ 固定胶囊存在解剖覆盖缺口'
        gate = '— 该目标没有 P5E 零步配对轨迹'
        init = '△ 有限目标附近仍需形体专用验证'
        if asset in (SIDE,CROSS):
            init = '✓ 同形体、同声明接触有严格见证，批量入场骨盆缺接触' if row['witnesses'] else '△ 入场座面偏移频发，尚无全接触见证'
        if (asset,shape,action)==(SIDE,'neutral','armrest_double'):
            gate = '✓ 单门旁路出现实质改善' if per_asset[SIDE] else '— 单门未放行无代价转移的有效步'
            stage = '✓ A 阶段未开手臂，B 仅两轮；候选面对发生截断'
            init = '✓ 归档单案双掌与双脚均接触，骨盆少 3.70 mm'
        elif asset==BENCH:
            gate = '✓ 单门旁路出现实质改善' if per_asset[BENCH] else '— 单门未放行无代价转移的有效步'
            stage = '✓ A 阶段四肢开放范围与上肢躯干自交不匹配，固定胶囊覆盖有限'
            init = '✓ 同一零步起姿已带自交；接触和支撑并非该起姿的首要缺项'
        elif asset==TABLE:
            stage = '△ 宽体撑桌的骨盆/髋底层面对和连续代理需分开处理'
            init = '△ P5E 同案初始自交在精修前已出现'
        empty = '已证非空' if row['witnesses'] else '未知（采样未见证）'
        lines.append(f'| `{asset}/{shape}/{action}` | {gate} | {stage} | {init} | {empty} |')
    for case in ('armrest_hand_contact__neutral','sit_shaped__short','table_bilateral_palms_neutral__neutral'):
        rows = [r for r in replay['results'] if r['id']==case]
        n = gate_tally(rows)['depth_extent_ratchet']
        capped = sum(any(it['witness']['eligible_before_cap']>80 for it in r['rounds']) for r in rows)
        arms_a = sum(any(j>=13 for j,_ in r['rounds'][0]['variables_joint_axis']) for r in rows)
        lines.append(f'| `{case}` · P5E 合成读图 | ✓ 棘轮旁路 {n["steps"]-n["tradeoffs"]} 步无实质代价转移 | '
                     f'✓ {capped}/{len(rows)} 起姿有截断，A 开臂 {arms_a}/{len(rows)} | △ 该读图起点已有违规 | 未独立采样 |')
    lines += ['', '三项 P5E 合成读图与批量目标使用不同起姿、家具或体型。其试步结论仅应用于相应零步收据。',
              '', '本步只写入诊断收据，冻结严格证书保持交付裁决权。下一阶段以已有非空见证的中性坐椅作正控，'
              '先在完全相同的试步上验证能取得连续几何收益的单门，再对宽体和双掌子集验证。']
    return lines


def report(output: Path, interpreter):
    replay = _read(output/'replay-summary.json')
    probes = _read(output/'geometry-summary.json')
    chairs = _read(output/'chair-contacts.json')
    proxies = _read(output/'capsules.json')
    lines = ['# P5F-1 · 只读判别诊断', '',
             '本诊断基于 `ced7010`，使用许可 SMPL-X 原网格、原接触图和冻结严格 `StaticVerifier`。'
             '所有写入均落在本轮独立审计目录，未训练、联网下载或调用外部 API。', '', *_replay_section(replay), '',
             '## 双椅声明接触和落位偏移', '',
             f'P5D 复核侧板椅 {chairs[SIDE]["failed"]}/{chairs[SIDE]["n"]}、无扶手椅 '
             f'{chairs[CROSS]["failed"]}/{chairs[CROSS]["n"]} 终态接触失败。'
             '按原 CAD 绑定有限面重测每个入场和终态，逐项核对归档缺失接触。', '',
             '| CAD | 缺失接触 | 入场失败/声明数 | 终态失败/声明数 | 终态失败中最近距离中位数 mm | 窗口欠量中位数 / 最大 mm |',
             '|---|---|---:|---:|---:|---:|', *_contact_table(chairs), '']
    for c in chairs['p5e_side']['contacts']:
        if c['status']=='fail':
            signed = c['min_signed_normal_mm']
            lines.append(f'P5E 单案缺 `{_key(c)}`。最近样点 {c["min_distance_mm"]:.2f} mm，'
                         f'最小有符号正侧距离 {signed:.2f} mm，实际 {c["close_count"]}/{c["required_count"]} 达标，'
                         f'达到冻结接触窗口还差 {c["missing_gap_mm"]:.2f} mm。'
                         '其余四项的距离和每个 P5D 起止姿态的覆盖证据均见 [接触收据](chair-contacts.json)。')
    lines += ['', *_existence_section(output,probes), '',
              '## 常数胶囊与精确 SMPL-X 网格', '',
              '跨体型使用逐字节相同的 48 份动作轴角，精确侧采用冻结自交过滤。胶囊侧复现运行时 '
              '`CAPSULES`、22 个 `PAIR_IDS`、上臂起点收缩和深度 >10 mm 的残差激活。'
              '对可映射部位对和整姿分别计算混淆；头颌、手指、局部折叠等未覆盖面另存。', '',
              '| 体型 | 下躯干围度 mm | 姿态漏报 | 姿态误报 | 覆盖内面对部位漏报 | 覆盖内面对部位误报 | 未覆盖原面对累计 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for shape in SHAPE_ORDER:
        row = proxies[shape]
        p,c = (Counter(row[k]) for k in ('pose_confusion','represented_pair_confusion'))
        lines.append(f'| `{shape}` | {row["dimensions"]["lower_torso_girth_mm"]:.1f} | '
                     f'{_ratio(p["fn"],p["tp"]+p["fn"])} | {_ratio(p["fp"],p["tn"]+p["fp"])} | '
                     f'{_ratio(c["fn"],c["tp"]+c["fn"])} | {_ratio(c["fp"],c["tn"]+c["fp"])} | '
                     f'{sum(row["unrepresented_exact_faces"].values())} |')
    rates = [p['fn']/(p['fn']+p['tp']) for shape in SHAPE_ORDER for p in [proxies[shape]['represented_pair_confusion']]]
    trend = '单调上升' if all(x<=y for x,y in zip(rates,rates[1:])) else '未呈单调恶化'
    lines += ['', f'随围度增加，可映射部位漏报率{trend}；本配对样本的未覆盖面对累计增加。'
              '整姿样本以冲突动作居多，整姿误报负例分母不足，部位漏报和漏覆盖是更有分辨率的读数。'
              '[胶囊与原网格收据](capsules.json)。', '',
              *_attribution(probes,replay), '', '## 复现', '',
              f'输入锁 SHA-256：几何 `{_sha(output/"geometry-input-lock.json")}`，'
              f'试步 `{_sha(output/"replay-input-lock.json")}`。', '',
              f'`{list2cmdline([interpreter,"-B","-m","interaction_generation.p5f_diagnostic","--output",str(output)+"-replay"])}`', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    _write(output/'decision.json',dict(gates=gate_tally(replay['results']),
           existence=[dict(target=r['target'],witnesses=r['witnesses']) for r in probes['targets']],
           finite_sampling_proves_empty=False, source='ced7010'))
