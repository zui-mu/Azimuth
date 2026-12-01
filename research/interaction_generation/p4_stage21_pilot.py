"""Replay the locked P4 stage 2 pilot with the current joint search, offline."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import CalledProcessError, TimeoutExpired, list2cmdline, run
import sys
from time import perf_counter

from . import p4_stage2_pilot as stage2


ARCHIVE = stage2.AUDIT / 'p4-stage2-pilot-20261130T102530Z'
LOCK_SHA = 'e0ce8d293fd144b6d35379e2d9b97670d312d15c0f03183b64c24330ee933303'
RECEIPTS_SHA = '37fb95771f136be06a581f92be054daf317ec745fb009a638aa7c9217c4dac19'
RENDERER = ARCHIVE.with_name(f'{ARCHIVE.name}-verification') / 'render_comparisons.py'
PREFIX = 'p4-stage2_1-pilot-'
JOINT_SOURCES = {'p4_joint_search.py', 'p4_nearfield.py', 'p4_support.py'}
CASE_IDS = (*stage2.CHAIRS, *(key for key, _, _ in stage2.PROBES))
FLAGS = ('physical', 'intent', 'complete')


def verify_input_lock(archived, live):
    """Check the full serialized input and budget, including scorer and per-case geometry."""
    ignored = {'command', 'model', 'engine_sha256'}
    # A relocated copy of the model is allowed only with the same locked model_sha256.
    archived_input = {key: value for key, value in archived.items() if key not in ignored}
    live_input = json.loads(stage2._json({key: value for key, value in live.items() if key not in ignored}))
    for key in sorted(archived_input.keys() | live_input.keys()):
        if key not in archived_input or key not in live_input or archived_input[key] != live_input[key]:
            raise ValueError(f'Stage 2 input lock mismatch: {key}')

    def frozen_engines(lock):
        return {key: value for key, value in lock['engine_sha256'].items() if key not in JOINT_SOURCES}

    if frozen_engines(archived) != frozen_engines(live):
        raise ValueError('Stage 2 frozen solver or geometry source hash mismatch')


def archived_receipts(directory, ids, expected_sha):
    digest = sha256()
    contents = {}
    for key in ids:
        raw = (directory / f'{key}.json').read_bytes()
        digest.update(f'{key}:{sha256(raw).hexdigest()}\n'.encode())
        contents[key] = raw
    if digest.hexdigest() != expected_sha:
        raise ValueError('Stage 2 archived case receipts SHA-256 mismatch')
    return {key: json.loads(raw) for key, raw in contents.items()}


def preflight(model):
    lock_bytes = (ARCHIVE / 'input-lock.json').read_bytes()
    if sha256(lock_bytes).hexdigest() != LOCK_SHA:
        raise ValueError('Archived Stage 2 input-lock.json SHA-256 mismatch')
    archived = json.loads(lock_bytes)
    if tuple(entry['id'] for entry in archived['cases']) != CASE_IDS:
        raise ValueError('Archived lock does not contain the expected eight cases in order')
    receipts = archived_receipts(ARCHIVE / 'cases', CASE_IDS, RECEIPTS_SHA)
    cases, scorer, live = stage2.load_cases(model)
    verify_input_lock(archived, live)
    joint = live['engine_sha256']
    if not JOINT_SOURCES <= joint.keys():
        raise ValueError('Current joint search source is missing')
    for entry in archived['cases']:
        row = receipts[entry['id']]
        if (row['id'], row['family']) != (entry['id'], entry['family']) or any(
                row[key]['steps'][0]['pose_sha256'] != entry['pose_sha256'] for key in ('baseline', 'joint')):
            raise ValueError(f"Archived receipt does not match its input: {entry['id']}")
    return cases, scorer, live, receipts


def same_baseline(archived, fresh):
    def trace(path):
        return [(r['pose_sha256'], r['physical'], r['intent'], r['metrics']) for r in path['steps']]

    return archived['arms'] == fresh['arms'] and trace(archived) == trace(fresh)


def support_split_cases(rows):
    """Choose the first evidence-backed support issue per action in lock order."""
    selected = {}
    for row in rows:
        joint, baseline = row['joint'], row['baseline']
        rejected = joint['support']['rejected']
        lost = baseline['arms']['B0']['physical'] and not joint['arms']['J']['physical']
        if stage2.needs_support_split(joint['ledger']) or (rejected and (lost or not joint['accepted_steps'])):
            family = row['family']
            action = 'chair' if family in ('chair_witness', 'armchair') else family
            selected.setdefault(action, dict(id=row['id'], family=family, action=action,
                                             rejected=rejected, lost_baseline_pass=lost))
    return list(selected.values())


def run_support_split(cases, rows, scorer, deadline, output):
    started = perf_counter()
    deadline = min(deadline, started + stage2.SPLIT_SECONDS)
    selected = support_split_cases(rows)
    if not selected:
        return dict(triggered=False, state='not_applicable', selected_cases=[], comparison=[])
    by_id = {case.id: case for case in cases}
    comparison = []
    state = 'completed'
    for entry in selected:
        key = entry['id']
        cache = {}
        try:
            for enabled in (False, True):
                result = stage2.run_path(by_id[key], scorer, True, deadline, enabled_support=enabled,
                                         max_iterations=4, certificate_cache=cache)
                comparison.append(dict(id=key, enabled_support=enabled, **result))
        except TimeoutError:
            state = 'incomplete_budget'
            break
    brief = [dict(id=r['id'], enabled_support=r['enabled_support'], arms=r['arms'],
                  support=r['support'], wall_s=r['wall_s']) for r in comparison]
    summary = dict(triggered=True, state=state, selected_cases=selected, comparison=brief,
                   wall_s=perf_counter()-started, iterations_each=4)
    stage2._write(output / 'support-split.json', dict(summary, comparison=comparison))
    return summary


def _counts(rows, path, arms):
    return {arm: {key: sum(row[path]['arms'][arm][key] for row in rows) for key in FLAGS} for arm in arms}


def summarize_replay(rows, preset, elapsed_s, split, *, official):
    if not official:
        return dict(recommendation='FOCUSED_DIAGNOSTIC', cases_completed=len(rows), pilot_wall_s=elapsed_s,
                    preset_support=preset, split=split)
    stats = stage2.summarize(rows, preset, elapsed_s, split)
    probes = [row for row in rows if row['family'] != 'chair_witness']
    stats['probe_outcomes'] = {path: _counts(probes, path, arms) for path, arms in (
        ('baseline', ('B0',)), ('archived_joint', ('J', 'PJ')), ('joint', ('J', 'PJ')))}
    stats['archived_joint_outcomes'] = _counts(rows, 'archived_joint', ('J', 'PJ'))
    down = sum(r['archived_joint']['decreasing_steps'] for r in probes)
    worse = sum(r['archived_joint']['decreasing_but_worse'] for r in probes)
    stats['decreasing_step_worsening']['archived_joint'] = dict(
        decreasing_steps=down, decreasing_but_worse=worse, rate=worse/down if down else None)
    stats['paired_changes'] = {}
    for before, arm, target in (('baseline', 'B0', 'J'), ('archived_joint', 'J', 'J'),
                                ('archived_joint', 'PJ', 'PJ')):
        flips = {}
        for flag in ('physical', 'complete'):
            gains, losses = [], []
            for row in probes:
                old, new = row[before]['arms'][arm][flag], row['joint']['arms'][target][flag]
                if old != new:
                    (gains if new else losses).append(row['id'])
            flips[flag] = dict(gained=gains, lost=losses, net=len(gains)-len(losses))
        stats['paired_changes'][f'{before}:{arm}->{target}'] = flips
    full = tuple(row['id'] for row in rows) == CASE_IDS
    if not full:
        stats['stage3_forecast'] = None
    stats['pilot_gates']['paired_eight'] = full
    stats['pilot_gates']['chairs_direct'] = stats['pilot_gates']['chairs_direct'] and all(
        row['joint']['arms']['J']['reason'] == 'direct_pass' and
        row['joint']['arms']['J']['selected_step'] == len(row['joint']['steps'])-1 and
        all(step['physical'] for step in row['joint']['steps'])
        for row in rows if row['family'] == 'chair_witness')
    stats['recommendation'] = 'GO_PENDING_REGRESSIONS' if all(stats['pilot_gates'].values()) else 'NO_GO'
    return stats


def render_report(rows, stats):
    lines = ['# P4 阶段 2.1 复验', '', f"**{stats['recommendation']}**", '',
             '归档读取阶段 2 的 J/PJ。本轮 B0 从头复跑，逐案核对姿态哈希轨迹和验收结果。',
             '每格依次为物理、冻结意图、双通过。J 关闭候选保护，PJ 开启。', '',
             '| 样本 | B0 | 旧 J | 旧 PJ | 新 J | 新 PJ | 支撑拒步 / LP / 全试步 | 近场回缩 |',
             '|---|---|---|---|---|---|---|---|']
    for row in rows:
        joint = row['joint']
        support = joint['support']
        arms = [row['baseline']['arms']['B0'], *(row['archived_joint']['arms'][a] for a in ('J', 'PJ')),
                *(joint['arms'][a] for a in ('J', 'PJ'))]
        score = ' | '.join('/'.join('✓' if arm[key] else '×' for key in FLAGS) for arm in arms)
        lines.append(f"| {row['id']} | {score} | {support['rejected']} / {support['lp_checks']} / "
                     f"{support['trials']} | {joint['ledger'].get('nearfield_backtracks', 0)} |")
    lines.extend(['', f"- 已完成 {stats['cases_completed']} 案，墙时 {stats['pilot_wall_s']:.2f} 秒。"])
    if stats.get('interrupted'):
        lines.append(f"- 中断原因 `{stats['interrupted']}`。")
    if stats['recommendation'] == 'FOCUSED_DIAGNOSTIC':
        lines.append('- 单案模式仅用于调试，整组门禁和阶段 3 外推待正式复验。')
    else:
        lines += ['', '## 门禁', '']
        lines.extend(f"- `{key}` {'通过' if passed else '未通过'}。"
                     for key, passed in stats['pilot_gates'].items())
        lines.append(f"- 扰动物理恢复新增 {stats['recovered']}，原通过丢失 {stats['lost']}。")
        for path, outcomes in stats['probe_outcomes'].items():
            for arm, counts in outcomes.items():
                lines.append(f"- `{path}/{arm}` 扰动终态物理通过 {counts['physical']}，双通过 {counts['complete']}。")
        for key, value in stats['decreasing_step_worsening'].items():
            rate = '无下降步' if value['rate'] is None else f"{value['rate']:.1%}"
            lines.append(f"- `{key}` 目标下降伴随物理退化 {value['decreasing_but_worse']} / "
                         f"{value['decreasing_steps']} 步（{rate}）。")
        support = stats['support']
        lines.append(f"- 联合臂共 {support['trials']} 次试步，执行 {support['lp_checks']} 次支撑检查，"
                     f"放行 {support['admitted']} 次、拒绝 {support['rejected']} 次。")
        lines.append(f"- 峰值常驻内存 {stats['peak_rss_bytes']/2**20:.1f} MiB。")
        estimate = stats['stage3_forecast']
        if estimate:
            lines.append(f"- 阶段 3 的 {estimate['total_budget_units']} 臂按共享轨迹串行外推，"
                         f"终态验收约 {estimate['sharing_protection_pairs_serial_s']/3600:.2f} 小时，"
                         f"完整先导轨迹约 {estimate['full_pilot_trace_serial_s']/3600:.2f} 小时。"
                         '磁盘预算和各阶段 P50 / P90 见 `summary.json`。')
        lines.append('- 全量单测与冻结回归由独立记录确认。')
    if stats['split']['triggered']:
        lines.append(f"- 分动作支撑拆分 `{stats['split']['state']}`，对照见 `support-split.json`。")
    if preset := stats['preset_support']:
        lines.append(f"- 旧扶手椅首步的支撑反例，起点可行 `{preset['before_feasible']}`，"
                     f"试步可行 `{preset['trial_feasible']}`，被门控拒绝 `{preset['rejected']}`。")
    lines.extend(['- `cases/` 保存新旧 J/PJ、B0、逐步物理验收、冻结意图和试步事件。',
                  '- 如需渲染，可在再次运行时指定 `--render`，或将本目录作为原阶段 2 渲染脚本的参数。'])
    return '\n'.join(lines) + '\n'


def replay(cases, scorer, lock, receipts, output, clock, *, official, render):
    output.mkdir(exist_ok=False)
    directory = output / 'cases'
    directory.mkdir()
    stage2._write(output / 'input-lock.json', lock)
    deadline = clock + stage2.PILOT_SECONDS
    main_deadline = deadline - stage2.SPLIT_SECONDS
    preset = next((stage2._preset_support(case) for case in cases if case.id == stage2.CHAIRS[1]), None)
    rows, interrupted = [], None
    for case in cases:
        cache = {}
        row = dict(id=case.id, family=case.family, archived_joint=receipts[case.id]['joint'])
        try:
            row['baseline'] = stage2.run_path(case, scorer, False, main_deadline, certificate_cache=cache)
            if not same_baseline(receipts[case.id]['baseline'], row['baseline']):
                raise ValueError(f'{case.id}: fresh B0 differs from the archived trajectory or decisions')
            row['joint'] = stage2.run_path(case, scorer, True, main_deadline, certificate_cache=cache)
        except (TimeoutError, ValueError) as exc:
            interrupted = str(exc)
            stage2._write(directory / f'{case.id}.partial.json', dict(row, interrupted=interrupted))
            break
        stage2._write(directory / f'{case.id}.json', row)
        rows.append(row)
        print(case.id, {key: value['reason'] for key, value in row['joint']['arms'].items()}, flush=True)

    split = run_support_split(cases, rows, scorer, deadline, output)
    rendered = 'not_requested'
    if render and rows:
        remaining = deadline-perf_counter()
        if remaining <= 0:
            rendered = 'skipped_budget'
        else:
            try:
                run([sys.executable, '-B', str(RENDERER), str(output)], check=True, timeout=remaining)
                rendered = 'completed'
            except (TimeoutExpired, CalledProcessError, OSError) as exc:
                rendered = f'{type(exc).__name__}: {exc}'
    stats = summarize_replay(rows, preset, perf_counter()-clock, split, official=official)
    stats.update(interrupted=interrupted, render=rendered)
    stage2._write(output / 'summary.json', stats)
    (output / 'REPORT.md').write_text(render_report(rows, stats), encoding='utf-8')
    print(output / 'REPORT.md', stats['recommendation'], flush=True)
    return int(interrupted is not None or stats['recommendation'] == 'NO_GO')


def configure_threads():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Alternate local path to the same SHA-256 licensed template')
    parser.add_argument('--output', type=Path, help=f'New {PREFIX}* directory under outputs/local_audit')
    parser.add_argument('--case', action='append', choices=CASE_IDS, help='Run a focused diagnostic. Repeatable.')
    parser.add_argument('--check-inputs', action='store_true', help='Verify the full lock without search or output files')
    parser.add_argument('--render', action='store_true', help='Use the original comparison renderer with remaining time')
    args = parser.parse_args(argv)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'IGL_NUM_THREADS'):
        os.environ[name] = '1'
    clock = perf_counter()
    configure_threads()
    cases, scorer, lock, receipts = preflight(args.model)
    cases = [case for case in cases if not args.case or case.id in args.case]
    lock.update(archive=dict(path=ARCHIVE, lock_sha256=LOCK_SHA, case_receipts_sha256=RECEIPTS_SHA),
                stage21_runner_sha256=stage2._sha(Path(__file__)),
                selected_cases=[case.id for case in cases], official=not args.case,
                command=list2cmdline([sys.executable, '-B', '-m', 'interaction_generation.p4_stage21_pilot',
                                     *(sys.argv[1:] if argv is None else argv)]))
    if args.check_inputs:
        print(stage2._json(lock), end='')
        return 0
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = (args.output or stage2.AUDIT / f'{PREFIX}{timestamp}').resolve()
    if output.parent != stage2.AUDIT.resolve() or not output.name.startswith(PREFIX):
        parser.error(f'Use a new direct child of outputs/local_audit named {PREFIX}*')
    return replay(cases, scorer, lock, receipts, output, clock, official=not args.case, render=args.render)


if __name__ == '__main__':
    raise SystemExit(main())
