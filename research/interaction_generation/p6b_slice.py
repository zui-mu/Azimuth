"""Offline P6B single-table slice, with a sealed runtime/score boundary."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .dual_track_evaluator import evaluate
from .p4_stage2_pilot import AUDIT, _load_scorer, _pose_sha, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p5b_e2e import _exact_visual, _render_pose
from .p5c_batch_yield import _readings
from .p5f2_batch import read_rows
from .p6b_kit import INTENT, VIEWS, load_kit, make_kit, table_inputs
from .p6b_runtime import (ARM_COUNTS, GROUP_SECONDS, OFF, SHAPES, SPEC, RegisteredViews,
                          _body_runtime, effective_cameras, search_arm)


RUN_ARMS = {name: ARM_COUNTS[name] for name in ('A_single', 'A_clean_multi')}
REGISTRATION_CODE = ('cad_reregistration.py', 'p6e_rim.py', 'camera_registration.py', 'batch_conditions.py',
                     'image_cad_gate.py', 'p5b_route_a.py', 'wholebody_orientation.py')


def _new_path(path, prefix, *, existing=False):
    path = path.resolve()
    if path.parent != AUDIT.resolve() or not path.name.startswith(prefix):
        raise ValueError(f'Use a dedicated {prefix} directory immediately under local_audit.')
    if path.exists() != existing:
        raise ValueError(f'Unexpected path status: {path}')
    return path


def _rgb_files(root):
    folder = (root/'rgb').resolve()
    if folder.parent != root:
        raise ValueError('RGB input escaped the development directory.')
    result = tuple((folder/f'{name}.png').resolve(strict=True) for name in VIEWS)
    if any(path.parent != folder for path in result):
        raise ValueError('RGB input escaped its own development RGB folder.')
    return result


def _score(model, cad, selected, row, readings, scorer):
    begin = perf_counter()
    if not selected:
        return dict(a_joint=False,b_joint=False,independent_intent='no_candidate',seconds=0.)
    evaluation = selected['evaluation']
    if readings is not None:
        _, _, verifier = _body_runtime(model,row['shape'])
        evaluation = evaluate(verifier,*selected['pose'],cad,selected['decision'].contacts,scorer=scorer,
                              readings=readings,decision=selected['decision'],spec=SPEC,
                              certificate=selected['proof'],anchor=selected['anchor'])
    a,b = (evaluation[key] for key in ('track_a','track_b'))
    runtime_pass = row['first_failed_layer'] is None
    return dict(a_joint=bool(runtime_pass and readings is not None and a['intent']['joint']),
                b_joint=bool(runtime_pass and readings is not None and b['intent']['joint']),
                strict=evaluation['strict_certificate']['status'],a_physical=a['physical'],b_physical=b['physical'],
                a_intent=a['intent']['intent'] if readings is not None else None,
                b_intent=b['intent']['intent'] if readings is not None else None,
                independent_intent='scored' if readings is not None else 'unscored',
                evidence=evaluation if readings is not None else None,seconds=perf_counter()-begin)


def _board(output, model, cad, cameras, images, shape, rows):
    size = (225,169)
    height = size[1]+24
    board = Image.new('RGB',(size[0]*(2+2*len(rows)),height*3),(236,240,244))
    draw = ImageDraw.Draw(board)
    scene = SimpleNamespace(cad=cad)
    arm_cameras = {
        row['arm']: effective_cameras(output/shape/row['arm'], cameras) if row.get('camera_reregister') else cameras
        for row in rows
    }
    for i,camera in enumerate(cameras):
        y = i*height
        view = camera['id']
        columns = [('Input '+view,images[i]), ('Visible CAD gate',output/shape/'A_single'/f'{view}-gate.png')]
        draw.text((8,y+5),columns[0][0],fill='#102635')
        draw.text((size[0]+8,y+5),columns[1][0],fill='#102635')
        for col,(_,path) in enumerate(columns):
            if path.is_file():
                with Image.open(path) as preview:
                    board.paste(preview.resize(size), (col*size[0],y+24))
        for arm_index,row in enumerate(rows):
            name = row.get('selected')
            if not name:
                continue
            root = output/shape/row['arm']
            final = _read(root/'selected-certificate.json')
            highlight = _exact_visual(dict(strict_certificate=final))
            for j,suffix in enumerate(('start','final')):
                col = 2+arm_index*2+j
                draw.text((col*size[0]+8,y+5),f"{row['arm']} / {suffix}",fill='#102635')
                pixels = _render_pose(root/f'{name}-{suffix}.npz',scene,arm_cameras[row['arm']][i],model,
                                      highlights=highlight if suffix=='final' else ())
                board.paste(pixels.resize(size), (col*size[0],y+24))
    board.save(output/f'{shape}-three-view.jpg',quality=91)


def _read_intent(path, scorer):
    if not path.is_file():
        return None, None
    if path.resolve().parent != path.parent.resolve():
        raise ValueError('Independent intent escaped the dedicated development bundle.')
    source = _read(path)
    return scorer.validate_readings(source), _sha(path)


def _report(output, run):
    out = ['# P6C 四腿桌掌足联动闭环','',
           f"图像来源 **{run['provenance']}**，两种体型共用同一组三图。"
           '四个 P5F 开关全 OFF，P5D 快速路径，每个候选 8 轮 / 30 s 软预算。'
           '每个方法的冷启动整组搜索预算同为 240 s，总候选上限 K=4。单起姿对照实际只尝试一个。'
           '躯干前倾角单列诊断，交付意图以独立封存评分为准。','']
    if run.get('controls'):
        out += ['## 图像门控制','',
                '| 控制 | 判定 | 整体 IoU | 整体偏差 px | 局部平均偏差 px | 局部可见 |',
                '|---|---|---:|---:|---:|---:|']
        for name,rec in run['controls'].items():
            g,l = rec['global_metrics'],rec['local']
            px = '—' if l['mean_edge_px'] is None else f"{l['mean_edge_px']:.2f}"
            out.append(f"| {name} | {rec['status']} | {g['iou']:.3f} | {g['symmetric_edge_px']:.2f} | "
                       f"{px} | {l['visible_fraction']:.1%} |")
        out += ['', '合成可见前景仅供三种控制使用。端到端复跑使用 DWPose 加 RGB 估计人物遮挡。']
    out += ['', '## 四组实测','',
            '| 体型 | 方法 | 实际候选/臂上限 | 选中候选 | 首次失败层 | 严格证书 | 产品 A/B 物理 | 独立意图 A/B | 联合 A/B | 运行/评分 s |',
            '|---|---|---:|---|---|---|---|---|---|---:|']
    for row in run['rows']:
        score = row['score']
        number = sum('pose_sha256' in c for c in row['candidates'])
        out.append(f"| {row['shape']} | {row['arm']} | {number}/{row['candidate_limit']} | {row.get('selected','—')} | "
                   f"{row['first_failed_layer'] or 'pass'} | {score.get('strict','—')} | "
                   f"{score.get('a_physical','—')}/{score.get('b_physical','—')} | "
                   f"{score.get('a_intent','—')}/{score.get('b_intent','—')} | "
                   f"{score['a_joint']}/{score['b_joint']} | "
                   f"{row['cost']['runtime_wall_s']:.2f}/{score['seconds']:.2f} |")
    out += ['', '## 端到端成本','',
            '| 体型/方法 | 加载与 DWPose s | 图像门 s | 关键点融合与粗拟合 s | 准备/漏斗/入场证书 s | 搜索 s | 终验 s | 含独立评分 s |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in run['rows']:
        c = row['cost']
        trials = row['candidates']
        s = lambda keys: sum(r.get(k,0.) for r in trials for k in keys)
        out.append(f"| {row['shape']}/{row['arm']} | {c['loading_s']+c['dwpose_s']:.2f} | {c['image_gate_s']:.2f} | "
                   f"{c.get('keypoint_fusion_s',0.)+c.get('coarse_fit_s',0.):.2f} | "
                   f"{s(('candidate_prep_s','funnel_s','initial_cert_s')):.2f} | {s(('search_s',)):.2f} | "
                   f"{s(('final_eval_s',)):.2f} | {row['end_to_end_s']:.2f} |")
    out += ['', f"共享 CAD/标定输入核验 {run['shared_setup_s']:.2f} s 已分摊到端到端列。"
                f"独立图板开销 {run['review_s']:.2f} s 单列，总墙时 {run['run_wall_s']:.2f} s。"
                '本轮 0 训练、0 外网下载、0 外部 API。若干内层精确检查可能越过软预算，日志明确标记。','',
            '[中性体型三视角对照](neutral-three-view.jpg) · '
            '[短肢纤细体型三视角对照](short_slender-three-view.jpg) · [完整成本与证书账本](run.json) · '
            '[输入与配额锁](input-lock.json)','']
    (output/'REPORT.md').write_text('\n'.join(out),encoding='utf-8')


def run(kit, output, development=None, *, pilot_provenance=None, camera_reregister=False):
    started = perf_counter()
    output.mkdir()
    model,cad,source = table_inputs()
    manifest = load_kit(kit,cad,source)
    images = _rgb_files(development or kit)
    controls = None
    provenance = pilot_provenance or 'real AI development images; provider and generation time supplied outside this run'
    if development:
        generation = _read(development/'generation.json')
        provenance = generation['provenance']
        if generation['kit_sha256'] != _sha(kit/'kit.lock.json'):
            raise ValueError('Developed RGB camera kit does not match.')
        controls = _read(development/'controls'/'results.json')
        if {k:r['status'] for k,r in controls.items()} != generation['expected_control_status']:
            raise ValueError('The three image-gate controls did not pass.')
        if generation['rgb_sha256'] != dict(zip(VIEWS,map(_sha,images),strict=True)):
            raise ValueError('Developed RGB files changed.')
    from unified_v1._core.dwpose import DETECTOR_NAME, POSE_NAME
    from unified_v1.runtime import ASSETS

    sources = ('p6b_slice.py','p6b_runtime.py','p6b_image_gate.py','p6b_kit.py','p6c_seeding.py','hand_seed.py',
               'boundary_funnel.py','p4_joint_search.py','dual_track_evaluator.py')
    if camera_reregister:
        sources += REGISTRATION_CODE
    lock = dict(
        kit=str(kit),kit_sha256=_sha(kit/'kit.lock.json'),images={str(p):_sha(p) for p in images},
        assets=source,detector_sha256={name:_sha(ASSETS/name) for name in (DETECTOR_NAME,POSE_NAME)},
        code={name:_sha(Path(__file__).with_name(name)) for name in sources},
        p5f_switches=vars(OFF),shapes=SHAPES,arm_limits=RUN_ARMS,group_candidate_cap=4,
        search_budget_s=GROUP_SECONDS,provenance=provenance)
    if camera_reregister:
        lock['camera_reregister'] = True
    _write(output/'input-lock.json', lock)
    shared_setup = perf_counter()-started
    rows, selections = [], []
    registered = None
    for shape in SHAPES:
        (output/shape).mkdir()
        for arm in RUN_ARMS:
            folder = output/shape/arm
            data,selected = search_arm(model,cad,kit,manifest,images,shape,arm,folder,
                                       capture_raw=pilot_provenance is not None,
                                       camera_reregister=camera_reregister, registered=registered)
            if camera_reregister and registered is None:
                registered = RegisteredViews.from_arm(folder, data)
            rows.append(data)
            selections.append(selected)
            print(shape,arm,data['first_failed_layer'] or 'runtime_pass',data['cost']['runtime_wall_s'],flush=True)
    # Independent intent is read only after every runtime selection is persisted.
    scorer,_ = _load_scorer()
    intent = development/'score-only'/'intent.json' if development else kit/'intent.json'
    readings, digest = _read_intent(intent,scorer)
    for row,selected in zip(rows,selections,strict=True):
        score = _score(model,cad,selected,row,readings,scorer)
        if row['first_failed_layer'] is None and not (score['a_joint'] or score['b_joint']):
            row['first_failed_layer'] = 'intent_unscored' if readings is None else 'independent_intent'
        row['score'] = score
        row['end_to_end_s'] = row['cost']['runtime_wall_s']+score['seconds']+shared_setup/len(rows)
        _write(output/row['shape']/row['arm']/'scored.json',score)
    mark = perf_counter()
    for shape in SHAPES:
        _board(output,model,cad,manifest['cameras'],images,shape,[r for r in rows if r['shape']==shape])
    summary = dict(controls=controls,provenance=provenance,rows=rows,independent_intent_sha256=digest,
                   shared_setup_s=shared_setup,review_s=perf_counter()-mark,run_wall_s=perf_counter()-started)
    _write(output/'run.json',summary)
    _report(output,summary)


def positive(output):
    """A diagnostic-only backend control. Never runs in the image-to-candidate command."""
    folder = output/'positive-control'
    folder.mkdir()
    model,cad,_ = table_inputs()
    archived = AUDIT/'p5d-autopsy-speedup-yield-20261201T042414140Z'/'batch'/'attempts.jsonl'
    wanted = ('table_variant__neutral__brace_double__00','table_variant__short_slender__brace_double__02')
    rows = {row['id']:row for row in read_rows(archived) if row['id'] in wanted}
    scorer,_ = _load_scorer()
    results = []
    for ident in wanted:
        row = rows[ident]
        _,_,verifier = _body_runtime(model,row['shape'])
        q,t = (np.asarray(row[key],dtype=np.float32) for key in ('q','t'))
        if _pose_sha(q,t) != row['pose_sha256'] or row['certificate']!='pass':
            raise ValueError('Archived positive control does not bind to a known strict certificate.')
        graph = row['decision']['contacts']
        evidence = evaluate(verifier,q,t,cad,graph,scorer=scorer,readings=_readings(scorer,INTENT,graph))
        strict = evidence['strict_certificate']['status']
        results.append(dict(id=ident,strict=strict,track_a=evidence['track_a']['physical'],
                            track_b=evidence['track_b']['physical']))
        _write(folder/f'{ident}.json',evidence)
    _write(folder/'summary.json',dict(archive_sha256=_sha(archived),results=results,runtime_use=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('make-kit','run','positive'))
    parser.add_argument('--kit',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--development',type=Path,help='Use the locked procedural development RGB bundle.')
    parser.add_argument('--camera-reregister', action='store_true', help='Register the CAD to each input view.')
    args = parser.parse_args(argv)
    if args.camera_reregister and args.phase != 'run':
        parser.error('--camera-reregister requires run.')
    configure_threads()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1103)
    if args.phase=='positive':
        positive(_new_path(args.output,'p6b-table-brace-slice-',existing=True))
        return
    kit = _new_path(args.kit,'p6b-real-ai-dev-kit-',existing=args.phase=='run')
    development = args.development.resolve() if args.development else None
    if development and (development.parent.parent != AUDIT.resolve() or
                         not development.parent.name.startswith('p6b-table-brace-slice-') or
                         not development.name.startswith('development')):
        raise ValueError('Procedural inputs must be inside a dedicated P6B development directory.')
    if args.phase=='make-kit':
        make_kit(kit,development)
    else:
        prefixes = ('p6c-table-brace-closure-', 'p6b-table-brace-slice-')
        if args.camera_reregister:
            prefixes += ('p6e-real-ai-reregister-',)
        run(kit, _new_path(args.output, prefixes), development, camera_reregister=args.camera_reregister)


if __name__ == '__main__':
    main()
