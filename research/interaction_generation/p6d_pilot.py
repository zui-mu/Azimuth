"""Three registered table-brace development sets. Score first, inspect shadow receipts afterwards."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
from subprocess import check_output
from time import perf_counter

import cv2
from PIL import Image

from . import p6b_slice
from .p4_stage2_pilot import AUDIT, _load_scorer, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p6b_kit import VIEWS, SIZE, load_kit, table_inputs
from .p6b_runtime import OFF, REGISTRATION_FILES, SHAPES, RegisteredViews, effective_cameras, search_arm
from .p6b_slice import RUN_ARMS
from .p6d_observations import PixelReplay, endpoint_shadow, image_evidence

SOURCE = AUDIT/'p6b-real-ai-dev-kit-20261201T150227Z-p6c'
KIT_SHA = '5ac8b7fedcbe329ffdd75d0e3e6c8213812248627f41e38c71a1d82f1a729a86'
SETS = ('set_01','set_02','set_03')
PROCEDURAL = AUDIT/'p6b-table-brace-slice-20261201T092047Z'/'development-locked'
HARNESS_CODE = ('p6d_pilot.py','p6d_observations.py')
P6E_RUN_PREFIX = 'p6e-real-ai-reregister-'
P6F_RUN_PREFIX = 'p6f-real-ai-backend-'


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def checked_folder(path, prefix, exists):
    path = path.resolve()
    if path.parent != AUDIT.resolve() or not path.name.startswith(prefix) or path.exists()!=exists:
        raise ValueError(f'Expected dedicated local audit path with prefix {prefix}, exists={exists}.')
    return path


def calibration(src, dest):
    if _sha(src/'kit.lock.json')!=KIT_SHA or (src/'kit.lock.sha256').read_text().strip()!=KIT_SHA:
        raise ValueError('P6C calibration identity changed.')
    files = _read(src/'kit.lock.json')['calibrated_files']
    (dest/'calibration').mkdir(parents=True)
    for name, digest in files.items():
        shutil.copyfile(src/name, dest/name)
        if _sha(dest/name)!=digest:
            raise ValueError(f'Calibration mismatch {name}')
    for name in ('kit.lock.json','kit.lock.sha256'):
        shutil.copyfile(src/name, dest/name)
    (dest/'rgb').mkdir()


def intent_template():
    return dict(status='draft', instructions=[
        '先只看本组三张生成图。填写后将 status 改为 sealed，再执行 run。',
        'readings 每项含唯一 id 和 clauses。互斥的完整读法各列一项。',
        '每条 clause 填 kind、part、surface、value、state、required、views。',
        'contact 可选 touch/clearance，support 可选 bearing/nonbearing。方向用 direction 且 surface 为 null。',
        '遮挡或矛盾可填 unknown/ambiguous，value 为 null。记录实际可见视图和动作特征。'],
        example=dict(kind='contact',part='right_palm',surface='table_top',value='clearance',
                     required=True,state='visible',views=['01_main']),readings=[])


def read_annotation(slot):
    path = slot/'intent.json'
    if not path.exists():
        return None
    payload = _read(path)
    if payload.get('status')=='draft':
        return None
    if payload.get('status')!='sealed':
        raise ValueError('Invalid annotation status.')
    return _load_scorer()[0].validate_readings(payload['readings'])


def init_workspace(root, *, simulated=False):
    root.mkdir()
    _write(root/'registration.json',dict(sets=SETS, kit_sha256=KIT_SHA, simulated=simulated,
                                         max_retries_per_view=1, registered_utc=stamp()))
    for name in SETS:
        slot = root/name
        calibration(SOURCE, slot)
        _write(slot/'intent.json',intent_template())
        _write(slot/'generation_meta.json',dict(status='pending', model_version=None, prompt_sha256=None,
            retry_policy='technical_failure_only_max_one_per_view', seed=None, anomaly=None,
            views={v:dict(retries=0, discarded_attempts=[], exception=None) for v in VIEWS}))
    (root/'COLLECTION_CHECKLIST.md').write_text(
        '# 三组真实 AI 开发采集\n\n'
        '1. 采图前确定同一模型精确版本、同一份三视图提示词文件及其 SHA-256。每组独立抽样并登记 seed 或平台收据。\n'
        '2. 先用主图定动作，再结合各自的原桌底图补两张辅图。保留原分辨率和文件名。每视图仅技术失败可重试一次，记录所有废片收据及异常。\n'
        '3. 每槽填 generation_meta.json。status 取 pending、discarded 或 ready。将图放入 rgb/。三槽始终计入分母。\n'
        '4. 看实际图片，独立填 intent.json 并标 sealed。缺失或 draft 记未评分。参考意图封存后再运行重建。\n'
        '5. 运行 python -B -m interaction_generation.p6d_pilot run --workspace "<本目录>"。人工复核和坐标替换在正式结果写定后执行。\n',
        encoding='utf-8')


def slot_status(slot, meta):
    if meta['status'] not in ('pending','discarded','ready'):
        raise ValueError('Unknown acquisition status.')
    if meta['status']!='ready':
        return meta['status']
    for view in VIEWS:
        path = slot/'rgb'/f'{view}.png'
        if not path.is_file():
            return 'incomplete_rgb'
        with Image.open(path) as image:
            if image.size!=SIZE or image.format!='PNG':
                return 'invalid_rgb'
            image.verify()
    return 'ready'


def protocol(meta):
    if not meta.get('model_version') or not re.fullmatch('[0-9a-fA-F]{64}',meta.get('prompt_sha256') or ''):
        raise ValueError('Provide model version and prompt SHA-256.')
    if meta['retry_policy']!='technical_failure_only_max_one_per_view' or set(meta['views'])!=set(VIEWS):
        raise ValueError('Invalid retry policy or view inventory.')
    for info in meta['views'].values():
        receipts = info['discarded_attempts']
        if (type(info['retries'])!=int or info['retries'] not in (0,1) or not isinstance(receipts,list)
                or len(receipts)!=info['retries'] or not all(receipts)):
            raise ValueError('Every retry needs its discarded attempt receipt.')
    return meta['model_version'],meta['prompt_sha256'].lower(),meta['retry_policy']


def count_groups(slots):
    if set(slots)!=set(SETS):
        raise ValueError('All three registered slots are required.')
    by_method = {}
    for arm in RUN_ARMS:
        by_method[arm] = {}
        for key in ('a_joint','b_joint'):
            per_shape = {s:[] for s in SHAPES}
            for name,rows in slots.items():
                for r in rows:
                    if r['arm']==arm and r['score'][key]:
                        per_shape[r['shape']].append(name)
            shared = set.intersection(*(set(names) for names in per_shape.values()))
            by_method[arm][key] = dict(per_shape=per_shape,both_shapes=sorted(shared))
    main = by_method['A_clean_multi']
    return dict(registered=3,gate_pass=sum(bool(rows) and all(r['image_gate']=='pass' for r in rows)
                                          for rows in slots.values()),
                a_joint_both_shapes=len(main['a_joint']['both_shapes']),
                b_joint_both_shapes=len(main['b_joint']['both_shapes']),methods=by_method)


def snapshot(root, output):
    registration = _read(root/'registration.json')
    if registration['sets']!=list(SETS) or registration['kit_sha256']!=KIT_SHA:
        raise ValueError('Registration differs from the P6D protocol.')
    log, policies, seen = {}, set(), set()
    for name in SETS:
        slot = root/name
        dest = output/name
        dest.mkdir()
        if not slot.is_dir():
            log[name] = dict(status='missing_registered_slot')
            continue
        try:
            meta = _read(slot/'generation_meta.json')
            _write(dest/'generation_meta.json',meta)
            status = slot_status(slot,meta)
            policy = protocol(meta) if status=='ready' else None
        except (OSError,ValueError,KeyError,TypeError) as error:
            log[name] = dict(status='invalid_acquisition',reason=str(error))
            continue
        log[name] = dict(status=status)
        if status!='ready':
            continue
        policies.add(policy)
        kit = dest/'p6b-real-ai-dev-kit-input'
        calibration(slot,kit)
        for v in VIEWS:
            shutil.copyfile(slot/'rgb'/f'{v}.png',kit/'rgb'/f'{v}.png')
        images = {v:_sha(kit/'rgb'/f'{v}.png') for v in VIEWS}
        if tuple(images.values()) in seen:
            log[name].update(status='duplicate_rgb',rgb_sha256=images)
            continue
        seen.add(tuple(images.values()))
        try:
            readings = read_annotation(slot)
        except (ValueError, TypeError, KeyError) as error:
            readings = None
            log[name]['intent_error'] = str(error)
        if readings is not None:
            _write(kit/'intent.json',readings)
        log[name].update(rgb_sha256=images, sealed_intent_sha256=_sha(kit/'intent.json') if readings else None,
                         source_form_sha256=_sha(slot/'intent.json') if (slot/'intent.json').exists() else None)
    if len(policies)>1:
        raise ValueError('Ready slots disagree on generator or prompt policy.')
    _write(output/'input-registration.json',dict(workspace=str(root),registration=registration,slots=log))
    return log


def postprocess(output, rows):
    model,cad,source = table_inputs()
    freq = Counter()
    dashboard = ['# 终态影子测量','',
                 '面积单位 cm²。LP 列为删除该部位后其他力射线的可行性。','',
                 '| 槽位 / 体型 / 方法 | 部位 | 原面积 | 2 / 5 / 10 mm | 去该组 LP |',
                 '|---|---|---:|---|---|']
    for name in SETS:
        if not rows[name]:
            continue
        base = output/name
        kit = base/'p6b-real-ai-dev-kit-input'
        cameras = _read(kit/'kit.lock.json')['cameras']
        overlay = {}
        for row in rows[name]:
            folder = base/'slice'/row['shape']/row['arm']
            shadow = endpoint_shadow(model,source['model']['model_sha256'],cad,folder,row)
            _write(folder/'b-calibration-shadow.json',shadow)
            if shadow['status']=='measured':
                freq['selected_endpoints'] += 1
                for patch in shadow['planar']:
                    geom = patch['geometry']
                    curve = ' / '.join(f"{geom['curve'][str(w)]['cm2']:.2f}" for w in (2,5,10))
                    dashboard.append(f"| {name} / {row['shape']} / {row['arm']} | {patch['part']} | "
                                     f"{geom['original_cm2']:.2f} | {curve} | {patch['statics']['without_group_status']} |")
                for k in ('adjacent_unknown_05_20mm','inner_vertex_evidence'):
                    for region,n in shadow[k].items():
                        freq[f'{k}/{region}/pairs'] += n
                        freq[f'{k}/{region}/endpoints'] += 1
                freq['cad_inside_endpoints'] += int(shadow['inside_body_vertices']+shadow['inside_cad_vertices']>0)
            if not overlay:
                raw = _read(folder/'detector.json')
                routed_file = folder/'image-observations.json'
                routed = _read(routed_file)['points'] if routed_file.exists() else None
                view_cameras = effective_cameras(folder, cameras) if row.get('camera_reregister') else cameras
                _write(base/'image-consistency.json',image_evidence(view_cameras,raw,row['gate_views'],cad,routed))
                for gate in row['gate_views']:
                    view = gate['view']
                    overlay[view] = dict(overlay=str((folder/f'{view}-gate.png').relative_to(base)),
                                         machine=gate['status'],human=None,note=None)
        _write(base/'diagnostic-keypoints.template.json',dict(
            instructions='从图像独立填写有效肩/肘/腕/踝的原画幅像素，例如右肘用 right_elbow。选择已过图像门且有接触角色的失败臂。',
            set=name,shape='neutral',arm='A_single',rgb_sha256={v:_sha(kit/'rgb'/f'{v}.png') for v in VIEWS},
            edits={}))
        _write(base/'gate_human_audit.json',dict(choices=['aligned','true_table_warp','occluded_unreadable',
                                                        'gate_false_reject','uncertain'],views=overlay))
    dashboard.extend(['','## 几何证据频次','','统计单位为各体型、方法选中的终态。同图组行相关。',
                      '相交面的生理性质保留为未标注。',''])
    dashboard.extend(f'- {key} = {value}' for key,value in sorted(freq.items()))
    (output/'SHADOW.md').write_text('\n'.join(dashboard)+'\n',encoding='utf-8')
    _write(output/'shadow-frequency.json',dict(unit='selected shape/method endpoint; paired methods share RGB',
                                               counts=dict(freq), biological_truth='unlabelled'))


def dry_workspace(root):
    init_workspace(root,simulated=True)
    src = PROCEDURAL
    generation = _read(src/'generation.json')
    slot = root/SETS[0]
    for v in VIEWS:
        path = src/'rgb'/f'{v}.png'
        if _sha(path)!=generation['rgb_sha256'][v] or generation['kit_sha256']!=KIT_SHA:
            raise ValueError('Dry input does not match its procedural lock.')
        shutil.copyfile(path,slot/'rgb'/path.name)
    _write(slot/'intent.json',dict(status='sealed', readings=_read(src/'score-only'/'intent.json')))
    meta = _read(slot/'generation_meta.json')
    meta.update(status='ready',model_version='procedural fixture',prompt_sha256=_sha(src/'generation.json'),seed=1103)
    _write(slot/'generation_meta.json',meta)
    meta.update(status='discarded',anomaly='simulated incomplete generation')
    _write(root/SETS[2]/'generation_meta.json',meta)


def registration_evidence(row):
    files = [*REGISTRATION_FILES, *(f'{view}-gate.png' for view in VIEWS)]
    if row.get('selected'):
        files.append('selected-certificate.json')
    return files


def run(root, output, *, camera_reregister=False):
    started = perf_counter()
    output.mkdir()
    log = snapshot(root,output)
    simulated = _read(root/'registration.json')['simulated']
    rows = {name:[] for name in SETS}
    for name, item in log.items():
        if item['status']=='ready':
            base = output/name
            p6b_slice.run(base/'p6b-real-ai-dev-kit-input',base/'slice',
                          pilot_provenance='offline procedural dry run' if simulated else 'real AI development',
                          camera_reregister=camera_reregister)
            rows[name] = _read(base/'slice'/'run.json')['rows']
    ledger = dict(simulated=simulated,slots=log,**count_groups(rows))
    if camera_reregister:
        ledger['camera_reregister'] = True
    _write(output/'delivery.json',ledger)
    frozen = _sha(output/'delivery.json')
    paired_inputs = {}
    for name in SETS:
        if rows[name]:
            base = output/name/'slice'
            for file in [base/'input-lock.json', *base.glob('*/*/runtime.json'), *base.glob('*/*/detector.json'),
                         *base.glob('*/*/scored.json')]:
                paired_inputs[str(file.relative_to(output))] = _sha(file)
            if camera_reregister:
                for row in rows[name]:
                    folder = base/row['shape']/row['arm']
                    for filename in registration_evidence(row):
                        file = folder/filename
                        paired_inputs[str(file.relative_to(output))] = _sha(file)
    postprocess(output,rows)
    if _sha(output/'delivery.json')!=frozen:
        raise RuntimeError('Formal delivery receipt changed during shadow observation.')
    _write(output/'completion.json',dict(delivery_sha256=frozen,paired_input_sha256=paired_inputs,
                                        registration_sha256=_sha(output/'input-registration.json'),
                                        head=check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parent,text=True).strip(),
                                        harness_sha256={p:_sha(Path(__file__).with_name(p)) for p in HARNESS_CODE},
                                        wall_s=perf_counter()-started,
                                        p5f_switches=vars(OFF),frontend='DWPose'))
    title = '# P6E 相机重配准 ' if camera_reregister else '# P6D '
    if camera_reregister and output.name.startswith(P6F_RUN_PREFIX):
        title = '# P6F 人桌交界边复核 '
    lines = [title+('程序化干跑' if simulated else '真实 AI 开发首测'),'',
             f"登记 3 组，图像门通过 {ledger['gate_pass']}/3。A_clean_multi 两种体型均联合交付，"
             f"严格产品轨 {ledger['a_joint_both_shapes']}/3，观感产品轨 {ledger['b_joint_both_shapes']}/3。",'',
             '| 槽位 | 采集 | 体型与方法 | 图像门 | 首次失败层 | 联合 A/B |',
             '|---|---|---|---|---|---|']
    for name in SETS:
        if not rows[name]:
            lines.append(f"| {name} | {log[name]['status']} | — | — | — | — |")
        for r in rows[name]:
            lines.append(f"| {name} | ready | {r['shape']} / {r['arm']} | {r['image_gate']} | "
                         f"{r['first_failed_layer'] or 'pass'} | {r['score']['a_joint']} / {r['score']['b_joint']} |")
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def diagnose(root, output, baseline, labels, *, camera_reregister=False):
    """Replay exactly one failed shape/method from the original sealed inputs."""
    config = _read(labels)
    name,shape,arm = (config[k] for k in ('set','shape','arm'))
    if name not in SETS or shape not in SHAPES or arm not in RUN_ARMS:
        raise ValueError('Unknown paired run.')
    registration = _read(baseline/'input-registration.json')
    if registration['workspace']!=str(root):
        raise ValueError('Paired workspace mismatch.')
    receipt = baseline/'delivery.json'
    seal = _read(baseline/'completion.json')
    if (_sha(receipt)!=seal['delivery_sha256'] or
            _sha(baseline/'input-registration.json')!=seal['registration_sha256'] or
            any(_sha(baseline/p)!=h for p,h in seal['paired_input_sha256'].items())):
        raise ValueError('Formal run is incomplete or changed.')
    slot = baseline/name
    kit = slot/'p6b-real-ai-dev-kit-input'
    official = slot/'slice'
    lock = _read(official/'input-lock.json')
    if lock.get('camera_reregister', False) != camera_reregister:
        raise ValueError('Diagnostic camera mode differs from its formal run.')
    if camera_reregister:
        if seal['harness_sha256'] != {p:_sha(Path(__file__).with_name(p)) for p in HARNESS_CODE}:
            raise ValueError('Paired diagnostic harness changed.')
        if not set(p6b_slice.REGISTRATION_CODE).issubset(lock['code']):
            raise ValueError('Missing paired camera registration dependencies.')
    for file,digest in lock['code'].items():
        if _sha(Path(__file__).with_name(file))!=digest:
            raise ValueError('Paired runtime source changed.')
    paths = p6b_slice._rgb_files(kit)
    images = dict(zip(VIEWS,map(_sha,paths),strict=True))
    if config['rgb_sha256']!=images or any(lock['images'][str(p)]!=_sha(p) for p in paths):
        raise ValueError('Independent pixels must be bound to the same RGB.')
    folder = official/shape/arm
    row = _read(folder/'runtime.json')
    old_score = _read(folder/'scored.json')
    if row['image_gate']!='pass' or not row.get('runtime_contacts') or old_score['a_joint'] and old_score['b_joint']:
        raise ValueError('Use a gate-passed failed arm with an inferred baseline contact graph.')
    model,cad,source = table_inputs()
    manifest = load_kit(kit,cad,source)
    from unified_v1._core.dwpose import DETECTOR_NAME, POSE_NAME
    from unified_v1.runtime import ASSETS
    if (source!=lock['assets'] or _sha(kit/'kit.lock.json')!=lock['kit_sha256']
            or vars(OFF)!=lock['p5f_switches'] or
            {k:_sha(ASSETS/k) for k in (DETECTOR_NAME,POSE_NAME)}!=lock['detector_sha256']):
        raise ValueError('Paired asset or research switch mismatch.')
    registered = None
    camera_proof = {}
    if camera_reregister:
        files = [official/'input-lock.json', folder/'runtime.json', folder/'detector.json', folder/'scored.json',
                 *(folder/file for file in registration_evidence(row))]
        if not row.get('camera_reregister') or any(
                str(path.relative_to(baseline)) not in seal['paired_input_sha256'] for path in files):
            raise ValueError('Missing sealed P6E camera or arm evidence.')
        registered = RegisteredViews.from_arm(folder, row)
        camera_proof['baseline_camera_evidence_sha256'] = {
            file: seal['paired_input_sha256'][str((folder/file).relative_to(baseline))]
            for file in registration_evidence(row)}
    diagnostic = PixelReplay(row,_read(folder/'detector.json'),config['edits'])
    output.mkdir()
    result,selected = search_arm(model,cad,kit,manifest,paths,shape,arm,output/'trial',diagnostic=diagnostic,
                                 camera_reregister=camera_reregister, registered=registered)
    scorer,_ = _load_scorer()
    readings,digest = p6b_slice._read_intent(kit/'intent.json',scorer)
    if digest!=registration['slots'][name]['sealed_intent_sha256']:
        raise ValueError('Sealed score input changed.')
    score = p6b_slice._score(model,cad,selected,result,readings,scorer)
    _write(output/'diagnostic.json',dict(included_in_delivery=False, set=name,shape=shape,arm=arm,
        baseline=str(official),baseline_delivery_sha256=_sha(receipt),input=config,
        baseline_failure=row['first_failed_layer'],paired_failure=result['first_failed_layer'],
        original_contacts=diagnostic.contacts, paired_score=score,original_score=old_score, **camera_proof))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('init-workspace','run','dry-run'))
    parser.add_argument('--workspace',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--diagnostic-keypoints',type=Path)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--camera-reregister', action='store_true', help='Use registered CAD cameras and gates.')
    args = parser.parse_args(argv)
    if any(vars(OFF).values()):
        raise ValueError('P6D requires all four P5F switches OFF.')
    configure_threads()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1103)
    if args.command!='run' and (args.diagnostic_keypoints or args.baseline):
        parser.error('Diagnostic replay requires run.')
    if args.camera_reregister and args.command == 'init-workspace':
        parser.error('--camera-reregister requires run or dry-run.')
    if args.command=='init-workspace':
        root = checked_folder(args.workspace or AUDIT/('p6d-real-ai-workspace-'+stamp()),
                              'p6d-real-ai-workspace-',False)
        init_workspace(root)
        print(root)
        return
    if args.command=='dry-run':
        root = checked_folder(AUDIT/('p6d-dry-workspace-'+stamp()),'p6d-dry-workspace-',False)
        dry_workspace(root)
    else:
        if not args.workspace:
            parser.error('run requires --workspace')
        root = checked_folder(args.workspace,('p6d-real-ai-workspace-','p6d-dry-workspace-'),True)
    is_dry = root.name.startswith('p6d-dry-workspace-')
    if _read(root/'registration.json')['simulated'] is not is_dry:
        raise ValueError('Workspace provenance mismatch.')
    if bool(args.diagnostic_keypoints)!=bool(args.baseline):
        parser.error('Diagnostic replay requires both --diagnostic-keypoints and --baseline.')
    run_prefix = 'p6d-dry-run-' if is_dry else 'p6d-real-ai-run-'
    prefix = 'p6d-keypoint-diagnostic-' if args.diagnostic_keypoints else run_prefix
    if args.camera_reregister:
        run_prefix = 'p6e-dry-run-' if is_dry else P6E_RUN_PREFIX
        prefix = 'p6e-keypoint-diagnostic-' if args.diagnostic_keypoints else run_prefix
    run_prefixes = (run_prefix, P6F_RUN_PREFIX) if run_prefix == P6E_RUN_PREFIX else run_prefix
    output_prefix = prefix if args.diagnostic_keypoints else run_prefixes
    output = checked_folder(args.output or AUDIT/(prefix+stamp()),output_prefix,False)
    if args.diagnostic_keypoints:
        diagnose(root,output,checked_folder(args.baseline,run_prefixes,True),args.diagnostic_keypoints,
                 camera_reregister=args.camera_reregister)
    else:
        run(root,output,camera_reregister=args.camera_reregister)
    print(output)


if __name__=='__main__':
    main()
