"""P6A archive-only area and bounded witness readout."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from .acceptance import StaticVerifier
from .boundary_funnel import decode
from .dual_track_evaluator import MIN_SUPPORT_AREAS_M2
from .geometry import OriginalMesh
from .p4_stage2_pilot import AUDIT, _bound, _load_scorer, _pose_sha, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p5c_batch_yield import OPTIONS, load_body, load_cad, load_inputs
from .p5f2_batch import read_rows
from .p5f_geometry import CROSS, SIDE
from .p5f_search import ResearchOptions
from .p6a_area import area_audit, attribution, load_interval
from .p6a_probes import DESIGNS, get_sources, run_probe
from .render_node_b import CAMERAS, PANEL_SIZE, family_frames, font, raster


P5D = AUDIT/'p5d-autopsy-speedup-yield-20261201T042414140Z'
P5F1 = AUDIT/'p5f1-diagnostic-20261201T0634381705245Z'
P5F2 = AUDIT/'p5f2-ablation-and-384-20261201T0712533748183Z'
CASES = (f'{SIDE}__neutral__sit__00', f'{CROSS}__neutral__lean_rest__04')
ARCHIVES = {'P5D': P5D, 'P5F-2': P5F2}
BASE = '4dce99e9b80f6b7edf3717c9d2977b8fd9a08c12'


def _check_output(output):
    if output.parent != AUDIT.resolve() or not output.name.startswith('p6a-chair-audit-and-witness-'):
        raise ValueError('Use a new dedicated P6A audit folder under outputs/local_audit.')


def write_lock(output):
    lock_path = output/'input-lock.json'
    if lock_path.exists():
        raise FileExistsError(lock_path)
    model, items, inputs = load_inputs()
    options = asdict(ResearchOptions())
    if any(options.values()):
        raise ValueError('The P6A baseline requires every P5F option OFF.')
    previous = _read(P5F2/'batch'/'input-lock.json')
    source_files = [folder/'batch'/'attempts.jsonl' for folder in ARCHIVES.values()]
    source_files += [P5F2/'batch'/'input-lock.json']
    probes = []
    for design in DESIGNS:
        folder = P5F1/'existence'/('__'.join(design['target'])+'__00')
        source_files.extend(folder/name for name in ('results.json', 'poses.npz'))
        with np.load(folder/'poses.npz', allow_pickle=False) as poses:
            sources = get_sources(design, _read(folder/'results.json'), poses)
        count = len(sources)*(1+sum(stage['count'] for stage in design['stages']))
        probes.append(dict(**design, sources=sources, candidate_cap=count, optimizer_iterations=0,
                           archive=folder))
    bound = {}
    for item in items:
        if item['id'] in {SIDE, CROSS, *(d['target'][0] for d in DESIGNS)}:
            _, receipt = load_cad(item, surface_sha=previous['cads'][item['id']]['surface_sha256'])
            if receipt['cad_geometry_sha256'] != previous['cads'][item['id']]['cad_geometry_sha256']:
                raise ValueError('The P6A bound CAD differs from P5F2.')
            bound[item['id']] = receipt
    _, scorer = _load_scorer()
    modules = [Path(__file__).with_name(name) for name in
               ('p6a_audit.py', 'p6a_area.py', 'p6a_probes.py', 'acceptance.py',
                'dual_track_evaluator.py', 'solver_core.py', 'p4_joint_search.py')]
    _write(lock_path, dict(
        base=BASE, switches=options, baseline='P5D fast / P5F all OFF; no solver calls in P6A',
        source_files={str(path): _sha(path) for path in source_files}, sources_sha256={
            path.name: _sha(path) for path in modules}, assets=inputs, cads=bound, scorer=scorer,
        area_cases=CASES, probes=probes, strict_verifier=OPTIONS,
        budget_rule='Count only complete exact certificates before each deadline. One in-flight '
                    'noninterruptible certificate may finish after expiry and is discarded.',
        chair_sampler_fixed_seat_drop_mm=[-2, -4, -6, -8],
        independent_area_convention='Downward projection, finite original CAD seat triangles, '
                                    'Sutherland-Hodgman partial clipping, near threshold 2 mm.',
        geometry_positive='Horizontal synthetic seat, downward flat patch at +1 mm, 6 cm2.'))
    (output/'input-lock.sha256').write_text(_sha(lock_path)+'\n', encoding='ascii')


def _verified(output):
    lock_path = output/'input-lock.json'
    lock = _read(_bound(lock_path, (output/'input-lock.sha256').read_text().strip()))
    for f, hash_value in lock['source_files'].items():
        _bound(f, hash_value)
    for name, hash_value in lock['sources_sha256'].items():
        _bound(Path(__file__).with_name(name), hash_value)
    if lock['switches'] != asdict(ResearchOptions()) or any(lock['switches'].values()):
        raise ValueError('P5F switches are not frozen OFF.')
    model, items, inputs = load_inputs()
    scorer, scorer_lock = _load_scorer()
    if inputs != lock['assets'] or scorer_lock != lock['scorer']:
        raise ValueError('Audit model or scorer lock mismatch.')
    cads = {item['id']: load_cad(item, surface_sha=lock['cads'][item['id']]['surface_sha256'])[0]
            for item in items if item['id'] in lock['cads']}
    return lock, model, cads, scorer


def _distance_figure(path, title, plot):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    vertices, gap, within, seat = plot
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), layout='constrained')
    for face in seat:
        loop = np.r_[face[:, :2], face[:1, :2]]*1000
        axes[0].plot(*loop.T, color='0.58', lw=.8)
    scatter = axes[0].scatter(vertices[:, 0]*1000, vertices[:, 1]*1000, c=gap,
                              cmap='coolwarm', vmin=-10, vmax=30, s=5, rasterized=True)
    axes[0].set(aspect='equal', xlabel='CAD lateral (mm)', ylabel='CAD forward (mm)',
                title='Seat projection and skin vertices')
    fig.colorbar(scatter, ax=axes[0], label='Signed gap (mm)')
    axes[1].scatter(vertices[~within, 1]*1000, gap[~within], s=3, color='0.6', label='Outside finite seat')
    axes[1].scatter(vertices[within, 1]*1000, gap[within], s=4, label='Inside finite seat')
    for mm in (0, 2, 5, 10):
        axes[1].axhline(mm, linestyle='--', lw=.8, color='0.35')
    axes[1].set(xlabel='CAD forward (mm)', ylabel='Signed gap (mm)', title='Height slice vs. plane')
    axes[1].legend(loc='best', fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _positive():
    seat = np.array([[-.03, -.03, 0.], [.03, -.03, 0.], [.03, .03, 0.], [-.03, .03, 0.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    cad = OriginalMesh(seat, faces, {'seat': [0, 1]})
    skin = np.array([[-.015, -.010, .001], [.015, -.010, .001], [.015, .010, .001], [-.015, .010, .001]])
    labels = np.zeros(4, dtype=int)
    edge = dict(body_part='pelvis', surface='seat', role='support', samples=list(range(4)))
    area, plot = area_audit(skin, faces[:, ::-1], labels, cad, edge)
    if not np.isclose(area['production_cm2'], 6.) or not np.isclose(area['clipped']['2']['cm2'], 6.):
        raise ValueError('The 6 cm² analytic reference failed.')
    contacts = [dict(edge, status='pass', points_m=cad.nearest(skin, 'seat').closest_m,
                     normals=np.tile([0., 0., 1.], (4, 1)))]
    return dict(id='analytic_6cm2_positive', archive='geometry control', area=area,
                lp=load_interval([0., 0., .50], contacts), attribution='calibration_positive',
                geometry_note='Seat-only known positive. Synthetic patch, no body certificate.'), plot


def chairs(output, model, cads):
    folder = output/'area'
    folder.mkdir()
    body, _ = load_body(model, 'neutral')
    verifier = StaticVerifier(body, **OPTIONS)
    labels = body.weights.numpy().argmax(axis=1)
    archives = {name: {row['id']: row for row in read_rows(root/'batch'/'attempts.jsonl')
                       if row['id'] in CASES} for name, root in ARCHIVES.items()}
    results = []
    for ident in CASES:
        for name, inputs in archives.items():
            row = inputs[ident]
            cad = cads[row['cad']]
            q, t = (np.asarray(row[k], dtype=np.float32) for k in ('q', 't'))
            if _pose_sha(q, t) != row['pose_sha256']:
                raise ValueError('Archived terminal pose hash changed.')
            graph = row['decision']['contacts']
            edge = next(e for e in graph if (e['body_part'], e['surface']) == ('pelvis', 'seat'))
            proof = verifier.evaluate(q, t, cad, graph)
            if proof['status'] != row['certificate'] or proof['checks'] != row['checks']:
                raise ValueError('Pose does not reproduce its archived strict result.')
            vertices, _ = decode(body, q, t)
            area, plot = area_audit(vertices, body.faces, labels, cad, edge)
            lp = load_interval(proof['support']['estimated_com_m'], proof['contacts'])
            support = proof['support']
            patches_below_min = row['blockers']['nondeclared_clearance_mm'] < 5.
            mixed = proof['status'] != 'pass' or patches_below_min
            required = MIN_SUPPORT_AREAS_M2['pelvis']*1.e4
            result = dict(id=ident, archive=name, pose_sha256=row['pose_sha256'],
                          archived_checks=proof['checks'], strict=proof['status'],
                          archived_a=row['a'], archived_b=row['b'],
                          original_support_load=support['normal_load_fractions'],
                          missing_support_groups=support['missing_support_groups'],
                          nondeclared_clearance_mm=row['blockers']['nondeclared_clearance_mm'],
                          area=area, lp=lp, attribution=attribution(mixed, area['clipped']['2']['cm2'],
                                                                  area['production_cm2'], required))
            _distance_figure(folder/f'{name}-{ident}.png', f'{name} / {ident}', plot)
            results.append(result)
    positive, plot = _positive()
    _distance_figure(folder/'analytic_6cm2_positive.png', 'Analytic 6 cm² seat patch (+1 mm)', plot)
    results.append(positive)
    _write(folder/'results.json', results)


def _render(path, body, cad, pose, proof, status):
    vertices, _ = decode(body, *pose)
    body_mesh = vertices[body.faces]
    highlights = sorted({face for pair in proof['self_intersection']['new_pairs'] for face in pair} |
                        {first for first, _ in proof['cad']['surface_pairs']})
    family = 'p6a'
    frames = family_frames({(family, family): [SimpleNamespace(body=body_mesh)]},
                           {family: {'triangles': cad.triangles}}, tuple(CAMERAS))[family]
    width, height = PANEL_SIZE
    image = Image.new('RGB', (3*width+40, height+88), (236, 240, 244))
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), status.replace('_', ' '), font=font(18, bold=True), fill='#102635')
    draw.text((10, 34), f"strict: {proof['status']} | CAD faces: {proof['cad']['surface_pair_count']} | "
              f"blocking self pairs: {proof['self_intersection']['new_pair_count']}",
              font=font(14), fill='#102635')
    for i, view in enumerate(CAMERAS):
        x = 10+i*(width+10)
        draw.text((x, 57), view.title(), font=font(14), fill='#102635')
        image.paste(raster(body_mesh, cad.triangles, frames[view], highlights, [.30, .59, .78]), (x, 76))
    image.save(path, quality=92)


def probes(output, lock, model, cads, scorer):
    top = output/'probes'
    top.mkdir()
    for design in lock['probes']:
        name = '__'.join(design['target'])
        body, atlas = load_body(model, design['target'][1])
        result = run_probe(top/name, design, Path(design['archive']), StaticVerifier(body, **OPTIONS),
                           cads[design['target'][0]], scorer, atlas, _render)
        print(name, result['classification'], result['evaluated'], flush=True)


def _tag(row):
    return f"{row['archive']} / {'侧板椅' if row['id'].startswith(SIDE) else '无扶手椅'}" if 'neutral' in row['id'] else '几何正例'


def report(output):
    lock = _read(output/'input-lock.json')
    measured = _read(output/'area'/'results.json')
    lines = ['# P6A 座面面积与有界见证审计', '',
             f"基点 `{BASE[:7]}`。四个 P5F 默认开关锁为 OFF。"
             f"输入锁 SHA-256 `{_sha(output/'input-lock.json')}`。本轮只读归档，未调用产品求解器。", '',
             '## 座面距离与面积', '',
             '距离以原 CAD 座面高度计，正值为上方。下表统计完整区域标签的网格，'
             '括号为小于 2/5/10 mm 的顶点数和三顶点均入窗的三角面数。有限面内的独立子集及全分位保存在明细。', '',
             '| 输入 | min/P5/P25/P50 mm | <2 mm v/f | <5 mm v/f | <10 mm v/f | 距离图 |',
             '|---|---:|---:|---:|---:|---|']
    for row in measured:
        ar = row['area']['distances']['labelled']
        qs = '/'.join(f'{x:.2f}' for x in ar['quantiles_mm'])
        counts = [f"{v['vertices']}/{v['faces']}" for v in ar['windows'].values()]
        filename = (f"{row['archive']}-{row['id']}" if 'neutral' in row['id'] else row['id'])+'.png'
        lines.append(f"| {_tag(row)} | {qs} | {' | '.join(counts)} | [距离图](area/{filename}) |")
    lines += ['', '面积每格为面数 / cm²。有限水平投影关仅用于拆解，原实现通过有限三角面最近点欧氏距离进窗，'
              '因此原实现列单列，允许很小的边缘外点计入。裁切列独立计算三角片落在有限座面及高度窗内的连续投影。', '',
              '| 输入 | 标签+局部半径 | 有限面内 | 逐顶点入窗 | 质心入窗 | 面朝向内 | 原实现窗内→朝向 | 独立裁切 2/5/10 mm |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in measured:
        a = row['area']
        s = a['stages']
        def cell(key):
            return f"{s[key]['faces']} / {s[key]['projected_cm2']:.2f}"
        values = [cell(k) for k in ('region', 'finite_inside', 'finite_all_vertices', 'finite_centroid', 'finite_facing')]
        prod = cell('production_window')+' → '+cell('production_facing')
        clipped = '/'.join(f"{a['clipped'][k]['cm2']:.2f}" for k in ('2', '5', '10'))
        lines.append(f"| {_tag(row)} | {' | '.join(values)} | {prod} | {clipped} |")
    lines += ['', '## 静力 LP 与归因', '',
              '载荷区间复用冻结摩擦锥、力/力矩平衡及每组至少 1% 法向载荷条件，目标项取座面力的竖直分量。'
              '去座面复算删除对应力射线和组下限。该可行性描述窗口内虚拟承点，和真实皮肤贴合独立。', '',
              '| 输入 | 原冻结证书 | 座面最小/最大载荷 | 无座面 LP | 非声明净空 mm | 归因 |',
              '|---|---|---:|---|---:|---|']
    for row in measured:
        lp = row['lp']
        ratio = '—' if lp['min_load_ratio'] is None else f"{lp['min_load_ratio']:.2%} / {lp['max_load_ratio']:.2%}"
        clear = row.get('nondeclared_clearance_mm')
        clear = '—' if clear is None else f'{clear:.2f}'
        lines.append(f"| {_tag(row)} | {row.get('strict', '几何正例')} | {ratio} | {lp['without_seat']} | "
                     f"{clear} | `{row['attribution']}` |")
    lines += ['', '[面积、顶点分位、各 LP 组及原收据明细](area/results.json)', '',
              '## 三个有界见证探针', '',
              '| 开发目标 | 完整证书数/候选上限 | 用时/时间上限 s | 严格+动作见证 | 最佳复查候选 CAD/自交/最大穿深 | 判定 | 图板 |',
              '|---|---:|---:|---:|---:|---|---|']
    for item in lock['probes']:
        name = '__'.join(item['target'])
        result = _read(output/'probes'/name/'results.json')
        reviewed = next(r for r in result['rows'] if r['id'] == result['reviewed'])
        worst = f"{reviewed['cad_pairs']}/{reviewed['self_pairs']}/{reviewed['depth_max_mm']:.2f} mm"
        lines.append(f"| {name} | {result['evaluated']}/{item['candidate_cap']} | "
                     f"{result['seconds']:.1f}/{item['seconds']} | {result['certified']} | {worst} | "
                     f"`{result['classification']}` | [三视角](probes/{name}/three-view.jpg) |")
    lines += ['', '逐尝试参数、接触状态、解剖深度、前倾与严格证书位于各探针目录。'
              '有限搜索无通过记为未见证。产品双轨仅对取得的严格见证另行评分。']
    for item in lock['probes']:
        name = '__'.join(item['target'])
        result = _read(output/'probes'/name/'results.json')
        stages = dict(Counter(r['stage'] for r in result['rows']))
        lines += ['', f"- **{name}** 共 {stages}。"
                  f" [候选账本](probes/{name}/results.json) · [复核原证书](probes/{name}/review-certificate.json)"]
        if product := result.get('product'):
            for letter in ('a', 'b'):
                track = product[letter]
                areas = ', '.join(f"{g['body_part']}={g['effective_projected_area_m2']*1e4:.2f} cm²"
                                  for g in track['support_groups'])
                lines.append(f"  - 轨 {letter.upper()} 物理 {track['physical']}，意图 {track['intent']}，"
                             f"联合 {track['joint']}，各承重点均 ≥4 cm² {track['all_patches_ge_4cm2']}，"
                             f"非声明净空 {product['clearance']['passed']}，面积 {areas}。")
    lines += ['', '## 复跑', '',
              '使用本机 Azimuth Python，按仓库运行说明配置 `PYTHONPATH` 和 `AZIMUTH_DEPS`。'
              '使用未被占用的 P6A 输出目录，依次执行 `lock`、`area`、`probes`、`report`。', '',
              '```powershell', 'python -B -m interaction_generation.p6a_audit <phase> --output <new-p6a-directory>',
              '```', '']
    path = output/'REPORT.md'
    with path.open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('lock', 'area', 'probes', 'report'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    _check_output(output)
    configure_threads()
    if args.phase == 'lock':
        output.mkdir(exist_ok=True)
        write_lock(output)
        return
    lock, model, cads, scorer = _verified(output)
    if args.phase == 'area':
        chairs(output, model, cads)
    elif args.phase == 'probes':
        probes(output, lock, model, cads, scorer)
    else:
        report(output)


if __name__ == '__main__':
    main()
