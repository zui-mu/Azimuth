"""Render certified batch representatives and write an auditable yield table."""

from collections import Counter
from subprocess import list2cmdline
from time import perf_counter
import textwrap

import numpy as np
from PIL import Image, ImageDraw

from .body import save_shape_pose
from .boundary_funnel import decode
from .p4_stage2_pilot import _bound, _write
from .p5c_proposals import SHAPES, action_group
from .render_node_b import CAMERAS, PANEL_SIZE, family_frames, font, raster


def _board(folder, cad_id, cad, rows, by_group, models, *, experiment='P5C'):
    representatives = {}
    for shape in SHAPES:
        group = by_group.get(f'{cad_id}/{shape}')
        if not group:
            continue
        for track in ('a', 'b'):
            selected = Counter()
            for ident in group[track]['kept']:
                action = action_group(rows[ident]['action'])
                if selected[action] >= 2:
                    continue
                selected[action] += 1
                representatives[ident] = dict(a=0, b=0)
        for ident in representatives:
            if rows[ident]['shape'] == shape:
                for track in ('a', 'b'):
                    representatives[ident][track] = sum(
                        rep == ident for rep in group[track]['representative'].values())
    # Put the neutral shape first and keep all models at the same scale for this CAD.
    meshes = []
    index = []
    poses = folder/'poses'
    for ident, counts in representatives.items():
        item = rows[ident]
        body = models[item['shape']]
        v, _ = decode(body, item['q'], item['t'])
        certificates = item['evidence']['strict_certificate']
        highlights = list({int(face) for face, _ in certificates['cad']['surface_pairs']})
        arm = item['search']
        path = ('certified seed' if arm['steady_stop'] == 'input' else
                'recovered' if arm['steady_stop'] == 'recovered' else 'searched terminal')
        label = (f"{item['shape']} / {item['action']} / #{item['variant']:02d}\n"
                 f"A {'PASS' if item['a']['joint'] else '--'}  B {'PASS' if item['b']['joint'] else '--'}"
                 f"  |  cluster A:{counts['a']} B:{counts['b']}\n"
                 f"{path} / {arm['accepted_steps']} accepted steps"
                 f" / {item['strict_cad_pairs']} CAD pairs")
        meshes.append((v[body.faces], highlights, label))
        pose_path = poses/f'{ident}.npz'
        save_shape_pose(pose_path, item['q'], item['t'], body.betas.tolist())
        index.append(dict(id=ident, pose_path=pose_path.relative_to(folder).as_posix(),
                          track_members=counts, solver_path=path))
    if not meshes:
        meshes.append((np.empty((0, 3, 3)), [],
                       'No representative passed product/intent gates.\nCAD shown for reference.'))
    from types import SimpleNamespace
    frames = family_frames({(cad_id, cad_id): [SimpleNamespace(body=m[0]) for m in meshes if len(m[0])]},
                           {cad_id: {'triangles': cad.triangles}}, tuple(CAMERAS))[cad_id]
    w, h = PANEL_SIZE
    left, gap, header = 294, 10, 78
    board = Image.new('RGB', (left+3*w+4*gap, header+len(meshes)*(h+gap)), (236, 240, 244))
    draw = ImageDraw.Draw(board)
    draw.text((gap, 7), cad_id, fill='#102635', font=font(24, bold=True))
    draw.text((gap, 46), f'{experiment} / certified pose review', fill='#102635', font=font(15))
    for i, view in enumerate(CAMERAS):
        draw.text((left+gap+i*(w+gap), 45), view.title(), fill='#102635', font=font(17, bold=True))
    for row, (body, highlights, label) in enumerate(meshes):
        y = header+row*(h+gap)
        for i, view in enumerate(CAMERAS):
            image = raster(body, cad.triangles, frames[view], highlights, [.30, .59, .78])
            board.paste(image, (left+gap+i*(w+gap), y))
        lines = [wrapped for line in label.splitlines() for wrapped in textwrap.wrap(line, width=35)]
        draw.multiline_text((gap, y+12), '\n'.join(lines), fill='#102635', font=font(14), spacing=5)
    path = folder/'boards'/f'{cad_id}.jpg'
    board.save(path, quality=91)
    return dict(board=path.relative_to(folder).as_posix(), representatives=index)


def write_review(folder, model, items, by_group, rows, totals, manifest):
    from .p5c_batch_yield import load_body, load_cad

    started = perf_counter()
    (folder/'boards').mkdir()
    (folder/'poses').mkdir()
    model = _bound(model, manifest['model_sha256'])
    models = {shape: load_body(model, shape)[0] for shape in SHAPES}
    index = {row['id']: row for row in rows}
    assets = {}
    for item in items:
        cad_id = item['id']
        cad, _ = load_cad(item, surface_sha=manifest['cads'][cad_id]['surface_sha256'])
        assets[cad_id] = _board(folder, cad_id, cad, index, by_group, models,
                                experiment='P5D' if 'p5d' in manifest else 'P5C')
    _write(folder/'review-index.json', assets)
    render_s = perf_counter()-started
    totals['measured_review_wall_s'] = render_s
    n, blocked, calls = (totals[k] for k in ('proposals', 'blocked', 'calls'))
    reasons = Counter()
    exemptions = Counter()
    for group in by_group.values():
        reasons.update(group['reasons'])
        exemptions.update(group['exemptions'])
    result = [
        '# P5D 批量复测与语义去重' if 'p5d' in manifest else '# P5C 批量产率与语义去重',
        '',
        f'固定种子 {manifest["limits"]["seed"]}。{len(by_group)} 个开发分组共 {n} 个几何模板提案。',
        f'每个起点使用 P4 Stage A/B，两阶段合计最多 {manifest["limits"]["iterations_per_start"]} 次迭代，'
        f'每起点 {manifest["limits"]["solver_seconds_per_start"]:.0f} s 软预算。'
        f'{sum(g["time_caps"] for g in by_group.values())} 个起点在检查点因预算停止，'
        f'{sum(g["reached_wall_budget"] for g in by_group.values())} 次调用的实测耗时达到或超过预算。'
        '检查点处理中的网格查询可持续到预算之后，当前终态仍走独立验收。'
        '无额外重起或托底。输入来自 CAD 和动作模板，未运行读图前端。',
        f'后端调用 {calls} 次，边界漏斗免去 {blocked}/{n} 次调用（{100*blocked/n:.2f}%）。'
        f'批量实测墙时 {totals["measured_batch_wall_s"]:.2f} s，四件家具的复核图板实测 {render_s:.2f} s。',
        '省时估算以同组已调用样本耗时中位数乘以省去的调用数为代理。'
        '被拦起点均未运行后端，因此其反事实耗时与节省的实际墙时未直接观测。',
        '',
        '## 各组通过数与交付数',
        '',
        '表内计数为物理通过 / 物理与接触意图通过 / 动作类别复核通过 / 双层去重后交付。',
        '',
        '| 家具 | 体型 | 提案 | 拦截 | 调用 | 检查点停止 / 实测超预算 | A 严格 | B 产品 | B 去重后类别 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for label, group in by_group.items():
        cad, shape = label.split('/')
        counts = [' / '.join(map(str, (group[t]['physical'], group[t]['joint'],
                                     group[t]['eligible'], len(group[t]['kept']))))
                  for t in ('a', 'b')]
        coverage = ', '.join(f'{name} ×{num}' for name, num in group['b']['action_counts'].items()) or '—'
        result.append(f"| {cad} | {shape} | {group['proposals']} | {group['blocked']} | "
                      f"{group['calls']} | {group['time_caps']} / {group['reached_wall_budget']} | "
                      f"{counts[0]} | {counts[1]} | {coverage} |")
    result += ['', '## 拦截与耗时账本', '',
               '| 拦截原因 | 数量 |', '|---|---:|']
    for reason in sorted(set(reasons)|{'girth_clearance_fail', 'compensation_exceeded', 'spatial_blocked',
                                         'under_containment_fail'}):
        result.append(f'| {reason} | {reasons[reason]} |')
    result += ['', f'可达性豁免（按接触边计） {dict(exemptions)}。',
               '', '| 分组 | 求解器累计 worker-s | 单起点中位数 s | 免除 worker-s 估算 |',
               '|---|---:|---:|---:|']
    for label, group in by_group.items():
        duration, avoided = (group[k] for k in ('solver_p50_s', 'avoided_solver_worker_s_estimate'))
        result.append(f"| {label} | {group['elapsed_solver_worker_s']:.2f} | "
                      f"{'—' if duration is None else format(duration, '.2f')} | "
                      f"{'—' if avoided is None else format(avoided, '.2f')} |")
    result += ['', '## 实测目标体型', '',
               '| 体型 | 平均臂长 mm | 平均腿长 mm | 漏斗髋宽 mm | 下躯干围度 mm | 上躯干围度 mm |',
               '|---|---:|---:|---:|---:|---:|']
    for shape, record in manifest['shapes'].items():
        result.append(f"| {shape} | " + ' | '.join(f'{m:.2f}' for m in record['measurements'].values()) + ' |')
    result += ['', '## 证据与复跑', '', '- [输入与版本锁](input-lock.json)',
               '- [逐起点账本](attempts.jsonl)', '- [双轨计数与合并映射](summary.json)',
               '- [代表姿势与图板索引](review-index.json)']
    result += [f"- [{cad}]({entry['board']})" for cad, entry in assets.items()]
    result += ['', '在原 Azimuth CPU 环境下将仓库的 `code` 与 `research` 加入 `PYTHONPATH`。'
               '若命令显式给定输出目录，复跑时使用新的 P5C 审计目录。', '', '```powershell',
               '& ' + list2cmdline(manifest['command']), '```', '']
    (folder/'REPORT.md').write_text('\n'.join(result), encoding='utf-8')
