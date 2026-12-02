"""Verify P9A receipts and render the audit report in the CPU environment."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .p8a_report import AUDIT, REFERENCE, VIEWS, check, digest, history_views, link, read, table


SOURCES = ('p6c', 'set_01')
SHAPES = ('neutral', 'short_slender')
CASES = tuple((s, h) for s in SOURCES for h in SHAPES)
PARTS = ('left_palm', 'right_palm', 'left_sole', 'right_sole')
DIRECTIONS = ('torso_lean', 'left_upper_arm', 'right_upper_arm', 'left_forearm', 'right_forearm')
DEFAULT = 'loo_weighted_2d'
ABLATIONS = ('full_2d_equal', 'weak_wrist_2d')
SEEDS = tuple(f'seed_{i}' for i in range(4))
WARM = 'seed_warm_p8a_fixed'
MODES = ('removed', 'replaced')
PRIMARY = ('raw', 'polish')
P8A = AUDIT/'p8a-joint-reachability-20261202T021649Z'
PRE = AUDIT/'p8a-autopsy-and-p9a-preflight-20261202T054048Z'
BOARD = 'p9a-comparison-three-view.jpg'
PLOT = 'p9a-loss-and-trajectories.png'
LOSS_TERMS = ('cad','contact','ground','sole','reprojection','bone','limits','self','balance','pose','oob')
TRACE_FIELDS = ('common_energy','lean_deg','pelvis_z_m','left_sole_min_z_m','right_sole_min_z_m',
                'min_sdf_m','out_of_grid_vertices')


def sealed_file(path, expected):
    check(path.is_file() and not path.is_symlink() and digest(path) == expected,
          f'File seal mismatch: {path}')
    return path


def read_input(path):
    shapes = dict(q=(55,3), t=(3,), betas=(10,), K=(3,3,3), R=(3,3,3), camera_t=(3,3),
                  uv=(3,55,2), confidence=(3,55), tabletop_lo_xy=(2,), tabletop_hi_xy=(2,),
                  tabletop_z=(), warm_q=(55,3), warm_t=(3,))
    with np.load(path, allow_pickle=False) as archive:
        check(set(archive.files) == {*shapes, *PARTS, 'loo_reliability'}, f'{path}: unexpected NPZ fields')
        arrays = {key: archive[key] for key in archive.files}
    for key, array in arrays.items():
        check(array.dtype.kind in 'fiu' and np.isfinite(array).all(), f'{path}: invalid numeric {key}')
        if key in shapes:
            check(array.shape == shapes[key], f'{path}: invalid shape for {key}')
        if key in PARTS:
            check(array.dtype.kind in 'iu' and array.ndim == 1 and array.size > 0
                  and np.all((0 <= array) & (array < 10475)), f'{path}: invalid indices for {key}')
    for key in ('q', 't', 'betas', 'warm_q', 'warm_t'):
        check(arrays[key].dtype == np.float32, f'{path}: {key} must be float32')
    check(arrays['loo_reliability'].shape in ((3,55), (55,)), f'{path}: invalid reliability shape')
    check((arrays['confidence'] >= 0).all() and (arrays['loo_reliability'] >= 0).all()
          and (arrays['tabletop_lo_xy'] < arrays['tabletop_hi_xy']).all(), f'{path}: invalid weights or tabletop')
    return arrays


@dataclass(frozen=True)
class Endpoint:
    pose: Path | None
    score: dict
    receipt: Path | None = None
    shadow: dict | None = None
    shadow_file: Path | None = None
    directions: dict | None = None
    errors: dict | None = None
    self_proxy: float | None = None


@dataclass
class Case:
    source: str
    shape: str
    folder: Path
    input_receipt: dict
    baseline: Endpoint
    fixed: Endpoint
    runs: dict
    endpoints: dict
    controls: dict
    intervention: dict | None = None

    def primary(self, mode, variant=DEFAULT):
        return self.endpoints[variant][self.runs[variant]['selected']][mode]

    def endpoint_rows(self):
        yield 'A_clean_multi', self.baseline
        yield 'P8A_fixed', self.fixed
        yield 'P9A_raw', self.primary('raw')
        yield 'P9A + P5D polish', self.primary('polish')
        yield 'warm raw', self.endpoints[DEFAULT][WARM]['raw']
        yield 'warm polish', self.endpoints[DEFAULT][WARM]['polish']


def certificate(endpoint):
    return endpoint.score.get('certificate') or {}


def strict_intent(endpoint):
    return endpoint.score.get('strict_intent')


def qualified(endpoint):
    return (endpoint.score.get('qualified') is True and endpoint.score.get('strict') == 'pass'
            and strict_intent(endpoint) is True)


def spatial_joint(endpoint):
    score = endpoint.score
    return (score.get('strict') == 'pass' and strict_intent(endpoint) is True
            and score.get('strict_joint') is True and score.get('boundary',{}).get('accepted') is True)


def physical(endpoint):
    return endpoint.score.get('strict') == 'pass' or any(
        endpoint.score.get(f'{track}_physical') is True for track in ('a', 'b'))


def self_pairs(endpoint):
    return endpoint.score.get('self_frozen_exact_pairs', certificate(endpoint).get('self_pairs'))


def max_depth(endpoint):
    return endpoint.score.get('self_max_local_depth_mm')


def proxy_miss(endpoint):
    return endpoint.self_proxy == 0 and bool(self_pairs(endpoint))


def supported_partial(endpoint):
    proof = certificate(endpoint)
    checks = proof.get('checks', {})
    # A demonstrated false negative after contact and support pass isolates the proxy gap.
    return (proxy_miss(endpoint) and checks.get('contacts') == 'pass' and checks.get('support') == 'pass'
            and proof.get('cad_pairs') == 0 and proof.get('inside_vertices') == 0
            and checks.get('naturalness') == 'pass')


def grade(cases):
    controls = [cases['p6c', shape] for shape in SHAPES]
    real = [cases['set_01', shape] for shape in SHAPES]
    positive = {mode: sum(qualified(case.primary(mode)) for case in controls) for mode in PRIMARY}
    delivered = {mode: [case.shape for case in real if qualified(case.primary(mode))]
                 for mode in PRIMARY}
    diagnostic = [(case.shape, variant, seed, mode)
                  for case in real for variant, seeds in case.endpoints.items()
                  for seed, modes in seeds.items() for mode, endpoint in modes.items()
                  if seed is not None and (physical(endpoint) or supported_partial(endpoint))]
    if max(positive.values()) < len(SHAPES):
        label = 'G3'
    elif any(delivered.values()):
        label = 'G1'
    elif diagnostic:
        label = 'G2'
    elif all(row['status']=='completed' for case in real for run in case.runs.values()
             for row in run.get('rows',{}).values()):
        label = 'G4'
    else:
        label = None
    fixed = [case.shape for case in real if qualified(case.fixed)]
    return label, positive, delivered, diagnostic, fixed


def case_input(root, source, shape, protocol):
    folder = root/'cases'/source/shape
    receipt = read(folder/'input-receipt.json')
    expected = protocol['assets']['shape_inputs_sha256'][f'{source}/{shape}']
    check((receipt['source'], receipt['shape'], receipt['input_sha256']) == (source, shape, expected),
          f'{folder}: input receipt differs from protocol')
    check(receipt['assets']['model']['model_sha256'] == protocol['assets']['model_sha256'],
          f'{folder}: input model mismatch')
    return folder, receipt, read_input(sealed_file(folder/'input.npz', expected))


def read_endpoint(folder, label, row, marker):
    score_file = folder/'cpu'/f'{label}-score.json'
    check(read(score_file) == row, f'{score_file}: endpoint score differs from case summary')
    if marker is None:
        check(row['status'] == 'no_candidate' and row['pose_file'] is None,
              f'{score_file}: unexpected endpoint')
        return Endpoint(None, row, score_file)
    check(row['status'] == 'scored' and all(row[key] == marker[key] for key in ('file_sha256','pose_sha256'))
          and row['pose_file'] == marker['file'], f'{score_file}: scored pose differs from the endpoint seal')
    file = Path(row['pose_file'])
    check(file.resolve().is_relative_to(folder.resolve()) or label == 'baseline', f'{file}: escaped case directory')
    pose = sealed_file(file, marker['file_sha256'])
    shadow = row.get('p7b_shadow')
    return Endpoint(pose, row, score_file, shadow, score_file if shadow else None,
                    directions=row.get('direction_angles'), self_proxy=row.get('self_proxy'))


def read_case(root, source, shape, protocol, protocol_hash, control_record):
    from .p9a_cpu import _load_run

    folder, inputs, arrays = case_input(root,source,shape,protocol)
    score = read(folder/'score.json')
    check((score['source'],score['shape'],score['protocol_sha256'],score['frontend']) ==
          (source,shape,protocol_hash,inputs), f'{folder}: CPU score uses a different input')
    expected_intent = read(REFERENCE[source]/'run.json')['independent_intent_sha256']
    check(score['independent_intent_sha256'] == expected_intent, f'{folder}: archived independent intent differs')
    marker = read(sealed_file(folder/'cpu/endpoint-seal.json',score['endpoint_seal_sha256']))
    check(marker['protocol_sha256'] == protocol_hash and marker['gpu_seals'] == score['gpu_seals']
          and set(marker['endpoints']) == set(score['rows']), f'{folder}: incomplete CPU endpoint seal')
    endpoints = {label:read_endpoint(folder,label,row,marker['endpoints'][label])
                 for label,row in score['rows'].items()}
    baseline = endpoints['baseline']
    historical = REFERENCE[source]/shape/'A_clean_multi'/'runtime.json'
    check(baseline.score['pose_sha256'] == read(historical)['selected_sha256'],
          f'{folder}: baseline differs from the original A_clean_multi')
    fixed = endpoints['P8A_fixed']
    check(fixed.score['pose_sha256'] == inputs['warm']['pose_sha256'], f'{folder}: fixed intervention changed')
    pools, runs = {}, {}
    variants = (DEFAULT, *ABLATIONS) if source == 'set_01' else (DEFAULT,)
    check(set(variants) == set(score['gpu_seals']), f'{folder}: unexpectedly missing or additional variant')
    for variant in variants:
        directory = folder/'gpu'/variant
        run = _load_run(directory,variant,protocol_hash,inputs['input_sha256'],arrays['betas'],variant==DEFAULT)
        summary = run['summary']
        check(summary['model_sha256']==protocol['assets']['model_sha256']
              and summary['sdf_sha256']==protocol['assets']['sdf_sha256']
              and summary['cad_sha256']==inputs['assets']['cad']['cad_geometry_sha256'],
              f'{directory}: GPU assets changed')
        ranked = sorted((run['rows'][seed]['energy'],-run['rows'][seed]['metrics']['min_sdf_m'],seed)
                        for seed in SEEDS if run['rows'][seed]['status']=='completed'
                        and run['rows'][seed]['metrics']['terminal_eligible'])
        check([entry[-1] for entry in ranked] == summary['ranked_ids']
              and (ranked[0][-1] if ranked else None) == run['selected'],
              f'{directory}: sealed GPU ranking differs from its terminal rows')
        check(run['sealed_sha256'] == score['gpu_seals'][variant]
              and run['selected'] == score['gpu_selection'][variant], f'{directory}: Top-1 changed')
        run['timing'] = score['gpu_time'][variant]
        launch = read(directory/'launch.json')
        check((launch['sealed_sha256'],launch['protocol_sha256'],launch['input_sha256']) ==
              (run['sealed_sha256'],protocol_hash,inputs['input_sha256']),
              f'{directory}: launch timing differs from the sealed run')
        check(run['timing']['total_process_wall_s']==launch['total_process_wall_s'],
              f'{directory}: CPU used another process timing')
        if variant==DEFAULT:
            warm = summary['timing']['warm_seconds']
            pure = launch['total_process_wall_s']-warm
            check(run['timing']['warm_seconds']==warm and run['timing']['primary_charged_s']==pure,
                  f'{directory}: CPU pure timing does not exclude the warm run')
        selected = run['selected']
        raw = {seed:{'raw':endpoints[f'{variant}_{seed}']} for seed in SEEDS}
        if variant == DEFAULT:
            if selected is not None:
                check(raw[selected]['raw'].score == endpoints['P9A_raw'].score,
                      f'{folder}: raw arm and locked Top-1 differ')
            else:
                raw[None] = {'raw':endpoints['P9A_raw']}
            raw[selected]['polish'] = endpoints['P9A_P5D_polish']
            raw[WARM] = dict(raw=endpoints['P9A_warm_p8a_fixed'],polish=endpoints['P9A_warm_P5D_polish'])
        else:
            if selected is None:
                raw[None] = {'raw':endpoints[f'{variant}_raw']}
            raw[selected]['polish'] = endpoints[f'{variant}_P5D_polish']
        for seed, modes in raw.items():
            base = modes['raw']
            if seed is None or run['rows'][seed]['status']=='error':
                check(all(endpoint.pose is None for endpoint in modes.values()),
                      f'{folder}: an error row unexpectedly acquired a pose')
                continue
            check(base.pose == directory/f'{seed}.npz', f'{folder}: CPU raw phase changed GPU endpoint')
            if 'polish' in modes:
                check(modes['polish'].score['parent_gpu_pose_sha256'] == base.score['pose_sha256'],
                      f'{folder}: polish used another raw endpoint')
        pools[variant], runs[variant] = raw, run
    case = Case(source,shape,folder,inputs,baseline,fixed,runs,pools,control_record,inputs['warm'])
    return case, arrays


def matching_cameras(case, arrays, cameras):
    context_file = P8A/case.source/case.shape/'context.json'
    context = read(sealed_file(context_file, case.input_receipt['context_sha256']))
    check(context['cameras'] == cameras and case.input_receipt['views'] == list(VIEWS),
          f'{case.folder}: archived camera context mismatch')
    for name, key in (('K', 'K'), ('R', 'R'), ('camera_t', 't')):
        expected = np.asarray([c[key] for c in cameras], dtype=np.float32)
        check(np.array_equal(arrays[name], expected), f'{case.folder}: camera field {name} differs')


def render_board(cases, inputs, destination):
    from PIL import Image, ImageDraw, ImageFont
    from .p5b_e2e import _render_pose
    from .p6b_kit import table_inputs

    width, height, label_height = 300, 225, 28
    header, row_height = 62, height+label_height
    board = Image.new('RGB', (5*width, header+len(CASES)*len(VIEWS)*row_height), '#edf1f6')
    draw = ImageDraw.Draw(board)
    title = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=15)
    draw.text((12, 8), 'P9A  |  Matched-camera endpoint review', font=title, fill='#182433')
    labels = ('Input RGB', 'Frozen A_clean_multi', 'P8A_fixed', 'P9A_raw', 'P9A + P5D polish')
    for col, label in enumerate(labels):
        draw.text((col*width+12, 39), label, font=small, fill='#182433')
    model, cad, assets = table_inputs()
    scene = SimpleNamespace(cad=cad)
    for index, key in enumerate(CASES):
        source, shape = key
        case = cases[key]
        lock, cameras, images, _ = inputs[source]
        check(case.input_receipt['assets'] == lock['assets'] == assets, f'{case.folder}: render assets changed')
        panels = list(case.endpoint_rows())[:4]
        for view_index, camera in enumerate(cameras):
            y = header+(index*len(VIEWS)+view_index)*row_height
            view = camera['id']
            draw.text((12, y+6), f'{source} / {shape} / {view}', font=small, fill='#182433')
            with Image.open(images[view]) as img:
                check(img.size == (camera['width'],camera['height']), f'{source}: image and camera sizes differ')
                board.paste(img.convert('RGB').resize((width,height), Image.Resampling.LANCZOS), (0,y+label_height))
            for col, (_, endpoint) in enumerate(panels, 1):
                x = col*width
                draw.text((x+12,y+6), f"strict {endpoint.score.get('strict')}  |  intent {strict_intent(endpoint)}",
                          font=small, fill='#182433')
                if endpoint.pose is not None:
                    image = _render_pose(endpoint.pose, scene, camera, model)
                    board.paste(image.resize((width,height), Image.Resampling.LANCZOS), (x,y+label_height))
    board.save(destination, quality=93, format='JPEG')


def payload_hashes(folder):
    payload = {}
    for path in folder.rglob('*'):
        if not path.is_file() or path.suffix in ('.log','.md'):
            continue
        if path.suffix=='.npz' or any(tag in path.stem for tag in ('trace','trajectory','energy','history')):
            payload[path.relative_to(folder).as_posix()] = digest(path)
    return payload


def control_table(root, controls, cases):
    rows = []
    for key in CASES:
        case = cases[key]
        wanted = case.controls['reference_hashes']
        ref = case.runs[DEFAULT]['folder']
        check(case.controls['selected'] == case.runs[DEFAULT]['selected'], f'{ref}: control parent changed')
        check(payload_hashes(ref)==wanted, f'{ref}: deterministic payload inventory changed')
        for mode in MODES:
            directory = case.folder/'negative-controls'/mode
            control = case.controls['by_control'][mode]
            seal_path = directory/'gpu/sealed.json'
            seal = read(seal_path)
            launch = read(directory/'gpu/launch.json')
            check((launch['sealed_sha256'],launch['protocol_sha256'],launch['input_sha256']) ==
                  (digest(seal_path),controls['protocol_sha256'],case.input_receipt['input_sha256']),
                  f'{directory}: unbound control process timing')
            selected = seal.get('selected_id',seal.get('selected'))
            same_selection = selected == case.runs[DEFAULT]['selected']
            same_input = digest(directory/'input.npz') == case.input_receipt['input_sha256']
            given = payload_hashes(directory/'gpu')
            differs = sorted(name for name in (wanted.keys()|given.keys()) if wanted.get(name)!=given.get(name))
            check(differs==control['differing_payloads']
                  and same_selection==control['same_selection'] and same_input==control['same_input']
                  and control['passed']==(same_selection and same_input and not control['differing_payloads']),
                  f'{directory}: control summary and payloads disagree')
            rows.append([*key,mode,same_input,same_selection,len(wanted),control['differing_payloads'],
                         launch['total_process_wall_s'],control['passed'],link(root,seal_path,'控制封存')])
    check(controls['passed'] == all(row[-2] for row in rows), 'Control aggregate differs')
    return table(['来源','体型','控制','同输入哈希','同纯池 Top-1','字节比对文件数','差异文件',
                  'GPU 进程墙时 s','通过','证据'],rows)


def endpoint_values(endpoint):
    row = endpoint.score
    return [row.get(k) for k in ('strict','strict_intent','a_physical','b_physical','a_intent','b_intent',
                                  'a_joint','b_joint','qualified')]


SCORE_COLUMNS = ['严格证书','冻结意图','物理 A','物理 B','意图 A','意图 B','联合 A','联合 B','裁决合格']


def endpoint_status(endpoint):
    score = endpoint.score
    return (score.get('gpu_status') or (score.get('polish') or {}).get('failure')
            or score.get('historical_runtime_failure') or score.get('status'))


def broader_rows(cases):
    for key in CASES:
        case = cases[key]
        yield from ((key, label, ep) for label,ep in case.endpoint_rows())
        for variant in ABLATIONS:
            if variant in case.runs:
                seed = case.runs[variant]['selected']
                for mode,endpoint in case.endpoints[variant][seed].items():
                    yield key, f'{variant} {mode}', endpoint


def scores_summary(root,cases):
    main, diagnostic, pools, bounds = [], [], [], []
    for key in CASES:
        case = cases[key]
        for i,(arm,endpoint) in enumerate(case.endpoint_rows()):
            row = [*key,arm,endpoint_status(endpoint),*endpoint_values(endpoint),link(root,endpoint.receipt,'CPU 终审')]
            (main if i < 4 else diagnostic).append(row)
        for variant,run in case.runs.items():
            selected = run['selected']
            if variant!=DEFAULT:
                for mode,endpoint in case.endpoints[variant][selected].items():
                    diagnostic.append([*key,f'{variant} {mode}',endpoint_status(endpoint),*endpoint_values(endpoint),
                                       link(root,endpoint.receipt,'CPU 终审')])
            hits = [seed for seed in SEEDS if spatial_joint(case.endpoints[variant][seed]['raw'])]
            bounds.append([*key,variant,selected,qualified(case.endpoints[variant][selected]['raw']),
                           selected in hits,len(hits),hits])
            for seed in SEEDS:
                endpoint = case.endpoints[variant][seed]['raw']
                gpu = run['rows'][seed]
                pools.append([*key,variant,seed,selected==seed,gpu['status'],gpu.get('energy'),
                              gpu['timing']['total_seconds'],gpu.get('metrics',{}).get('terminal_eligible'),
                              gpu.get('error'),
                              *endpoint_values(endpoint),link(root,endpoint.receipt,'CPU 终审')])
    header = ['来源','体型','臂','终态状态',*SCORE_COLUMNS,'证据']
    return (table(header,main),table(header,diagnostic),
            table(['来源','体型','2D 方案','Top-1','Top-1 含预算合格','Top-1 冻结终态命中',
                   '四起点冻结终态命中','离线命中起点'],bounds),
            table(['来源','体型','2D 方案','起点','Top-1','GPU 状态','末端能量','GPU 秒','可参加末端排名','错误',
                   *SCORE_COLUMNS,'证据'],pools))


def timing_table(cases,protocol):
    rows = []
    for key,label,endpoint in broader_rows(cases):
        case = cases[key]
        data = endpoint.score
        variant = label.split()[0] if label.split()[0] in ABLATIONS else DEFAULT
        gpu = case.runs[variant]['timing']
        comparison = label=='A_clean_multi' or label.startswith('P9A') or variant in ABLATIONS
        charged_gpu = gpu['primary_charged_s'] if comparison and label!='A_clean_multi' else None
        if label.startswith('warm'):
            charged_gpu = gpu['warm_seconds']
        front = case.input_receipt['frontend_charged_s'] if charged_gpu is not None and not label.startswith('warm') else None
        rows.append([*key,label,front,charged_gpu,data.get('boundary_elapsed_s'),data.get('polish_wall_s'),
                     data.get('cpu_frozen_score_seconds'),data.get('cpu_post_score_diagnostic_seconds'),
                     data.get('p7b_shadow_seconds'),data.get('runtime_wall_s'),data.get('charged_seconds'),
                     data.get('on_budget') if data.get('charged_seconds') is not None else None])
    gpu_rows = [[*key,variant,run['summary']['timing']['pure_k4_seconds'],
                *(run['timing'].get(k) for k in ('total_process_wall_s','warm_seconds',
                'primary_charged_s','warm_excluded_from_primary_time'))]
                for key,case in cases.items() for variant,run in case.runs.items()]
    cap = protocol['budget']['full_wall_seconds']
    return [
        table(['来源','体型','臂','计费前端 s','GPU 计费 s','原终态边界 s','P5D s','CPU 冻结评分 s',
               '深度及方向诊断 s','P7B s','运行小计 s','总计费 s',f'≤ {cap} s'],rows),
        table(['来源','体型','方案','纯四起点优化 s','GPU 进程墙时 s','热启优化 s','纯池计费 s','扣除热启计时'],gpu_rows),
    ]


def clause_states(score):
    result = {}
    for track,details in score.get('intent_clauses',{}).items():
        result[track] = {clause: state for reading in details['readings']
                         for state in ('match','mismatch','unknown','source_unreadable','optional')
                         for clause in reading.get(state,[])}
    return result


def describe_direction(part, readings, endpoint, states):
    directions = endpoint.directions or {}
    items = []
    for reading in readings:
        for clause in reading['clauses']:
            if clause['kind']!='direction' or clause['part']!=part:
                continue
            key = f"{reading['id']}:direction:{part}:"
            expected = clause['value'] or '未知'
            states_text = '/'.join(states.get(track,{}).get(key,'N/A') for track in ('strict','a','b'))
            items.append(f'{expected}: {states_text}')
    observed = directions.get('scorer_bins',{}).get(part)
    if part=='torso_lean':
        angle = directions.get('scorer_lean_deg')
        detail = f'{angle:.2f}°' if angle is not None else 'N/A'
    else:
        angles = directions.get('arms',{}).get(part,{}).get('angles_to_axes_deg') or {}
        nearest = sorted(angles,key=angles.get)[:2]
        detail = ' / '.join(f'{name} {angles[name]:.1f}°' for name in nearest) or 'N/A'
    return f'{observed or "未分档"} ({detail}) · '+('; '.join(items) or '源无此条款')


def intent_table(root,cases,readings):
    return table(['来源','体型','臂','躯干前倾','左上臂','右上臂','左前臂','右前臂','证据'],[
        [*key,label,*(describe_direction(part,readings[key[0]],endpoint,clause_states(endpoint.score))
                      for part in DIRECTIONS),link(root,endpoint.receipt,'全部条款与六轴角')]
        for key,label,endpoint in broader_rows(cases)])


def physics_table(root,cases):
    rows = []
    for key,label,endpoint in broader_rows(cases):
        row = endpoint.score
        proof = certificate(endpoint)
        contacts = {m['body_part']:m for m in row.get('contact_details',[])}
        gaps = []
        for part in PARTS:
            contact = contacts.get(part,{})
            status, gap = contact.get('status'), contact.get('p50_distance_mm')
            gaps.append(f'{status} / {gap:.3f}' if gap is not None else status)
        lp = row.get('frozen_lp',{})
        cad_depth = row.get('cad_depth') or {}
        scored = row.get('evidence') or {}
        track_lp = [(scored.get(f'track_{track}',{}).get('support',{}).get('equilibrium') or {}).get('status')
                    for track in ('a','b')]
        rows.append([*key,label,*gaps,proof.get('ground_min_mm'),lp.get('status'),lp.get('reason'),
                     *track_lp,proof.get('cad_pairs'),proof.get('inside_vertices'),
                     cad_depth.get('body_into_cad_mm'),cad_depth.get('cad_into_body_mm'),
                     self_pairs(endpoint),max_depth(endpoint),
                     link(root,endpoint.shadow_file,'P7B / CPU') if endpoint.shadow_file
                     else link(root,endpoint.receipt,'CPU')])
    return table(['来源','体型','臂','左掌','右掌','左足','右足','最低皮肤 Z mm','严格支撑','支撑／LP 原因',
                  'LP A','LP B','CAD 面对','双向包含点','人体入 CAD mm','CAD 入人体 mm',
                  '精确自交面对','局部自交深 mm','证据'],rows)


def proxy_table(root,cases):
    rows = []
    for key,case in cases.items():
        for variant,seeds in case.endpoints.items():
            for seed,modes in seeds.items():
                for mode,endpoint in modes.items():
                    proxy = endpoint.self_proxy
                    measured = proxy is not None and self_pairs(endpoint) is not None
                    rows.append([*key,variant,seed,mode,None if proxy is None else f'{proxy:.6g}',
                                 self_pairs(endpoint),max_depth(endpoint),
                                 proxy_miss(endpoint) if measured else None,link(root,endpoint.receipt,'证据')])
    measured = [r for r in rows if r[-2] is not None]
    positive = sum(r[6] > 0 for r in measured)
    missed = sum(r[-2] is True for r in measured)
    rate = f'{missed}/{positive}' if positive else 'N/A（精确阳性为零）'
    return (f'GPU 自交代理与 CPU 精确面对可配对的终态 {len(measured)} 项。'
            f'精确阳性中的零代理漏报 {rate}。'
            'P5D 抛光姿态的代理列按实际终态测量收据填写，原 GPU 起姿代理不移记到抛光结果。',table(
            ['来源','体型','2D 方案','起点','阶段','GPU 自交代理','CPU 精确面对','局部深度 mm','漏报','证据'],rows))


def interventions(root,cases):
    rows = []
    for key,case in cases.items():
        corr = case.intervention['signed_normal_correction_by_iteration_mm']
        rows.append([*key,case.intervention['pose_sha256'],corr,
                     *(ep.score.get('strict') for ep in (case.baseline,case.fixed,case.primary('raw'),case.primary('polish'))),
                     *(strict_intent(ep) for ep in (case.fixed,case.primary('raw'),case.primary('polish'))),
                     link(root,case.fixed.receipt,'反事实终审')])
    return table(['来源','体型','P8A_fixed 姿态 SHA-256','左/右法向修正 mm，按迭代',
                  '基线严格','fixed 严格','raw 严格','polish 严格','fixed 意图','raw 意图','polish 意图','证据'],rows)


def wrist_evidence(root,cases):
    rows = []
    for shape in SHAPES:
        case = cases['set_01',shape]
        context = P8A/'set_01'/shape/'context.json'
        wrist = read(context)['image_consistency']['right_wrist']
        defaults = (case.primary('raw').directions or {}).get('scorer_lean_deg')
        with np.load(case.folder/'input.npz',allow_pickle=False) as arrays:
            confidence = arrays['confidence'][:,21].tolist()
            weights = np.broadcast_to(arrays['loo_reliability'],(3,55))[:,21].tolist()
        for variant in (DEFAULT,*ABLATIONS):
            selected = case.runs[variant]['selected']
            endpoint = case.endpoints[variant][selected]['raw']
            lean = (endpoint.directions or {}).get('scorer_lean_deg')
            delta = lean-defaults if lean is not None and defaults is not None else None
            rows.append([shape,variant,wrist['routed_support'],wrist['leave_one_out_drift_mm'],confidence,
                         weights,lean,delta,link(root,context,'P8A 原观测与 LOO')])
    return table(['体型','方案','右腕路由支持','右腕留一漂移 mm','原像素置信度','输入 LOO 因子',
                  '终态前倾 °','较默认变化 °','原观测'],rows)


def source_readings(root, source, views):
    lock, _, _, _ = views
    path = (Path(lock['kit'])/'intent.json' if source=='set_01' else
            AUDIT/'p6b-table-brace-slice-20261201T092047Z/development-locked/score-only/intent.json')
    expected = read(REFERENCE[source]/'run.json')['independent_intent_sha256']
    return read(sealed_file(path,expected)), link(root,path,f'{source} 封存意图')


def verdict_text(cases,controls_passed):
    label, positive, delivered, diagnostic, fixed = grade(cases)
    raw, polish = positive['raw'], positive['polish']
    rows = [[mode,positive[mode],len(delivered[mode]),delivered[mode]] for mode in PRIMARY]
    p9a_hits = set(delivered['raw']) | set(delivered['polish'])
    added = sorted(p9a_hits - set(fixed))
    lost = sorted(set(fixed) - p9a_hits)
    diagnostic_rows = []
    for shape,variant,seed,mode in diagnostic:
        ep = cases['set_01',shape].endpoints[variant][seed][mode]
        diagnostic_rows.append([shape,variant,seed,mode,physical(ep),supported_partial(ep),qualified(ep)])
    notes = {
        'G1': ('批准 P9B 小规模可行性试点。范围为同一件家具、锁定 P9A 损失和 50 个预先登记的随机带噪初姿。'
               '试点门槛为一步网络前向的冻结验证通过率达到 P8A_fixed／几何基线，通过后再审全面扩训。'),
        'G2': ('暂缓 P9B。先按下表的已证物理解、热启路径或代理漏报定位损失项和起点策略。'
               '若离线命中来自未选种子，同时复核 GPU 排序。'),
        'G3': (f'同一主方法的 P6C 阳性对照未达到 2/2（raw {raw}/2，polish {polish}/2）。'
               'P9B 暂停。先定位优化目标、起点与参数化，set_01 的几何可解性继续由对照证据界定。'),
        'G4': ('已审终态的纯池、诊断热启与 2D 消融没有给出本文 G2 所需的物理解或可隔离代理差距。'
               '暂停此规格的 P9B。把两体型的原像素方向、右腕 LOO 支持与冻结分档逐条对读，'
               '由产品侧决定补拍或收窄交付意图。此裁决覆盖已登记预算及起点。'),
        None: '至少一个真实组 GPU 起点报错，完整穷尽条件未满足，裁决待复核。',
    }
    decision = notes[label]
    if not controls_passed:
        decision = '负对照有字节差异，工程放行暂停。以下为按终态成绩计算的待复核档位。'
    fixed_text = ('P8A_fixed 已联合合格的真实体型为 '+', '.join(fixed)+'。'
                  '若主臂无法增加交付，P9A 的后续价值优先按 P9B 教练候选审视。'
                  if fixed else '本次 P8A_fixed 双体型均未达到冻结联合合格。')
    return [
        f'## 裁决 {label or "待复核"}',
        '按预注册顺序 G3 → G1 → G2 → G4。P6C 需要同一纯通用主方法达到 2/2。'
        'set_01 的 G1 使用封存 Top-1 裸输出或其 P5D 抛光，且须通过严格证书、封存意图、边界和预算。'
        'G2 的局部情况取已见物理通过，或 CAD 清零、声明接触与静力通过但 GPU 零自交代理漏报的收据。'
        '四个纯起点、热启和重投影变体均按已完成的核验范围进入诊断。',
        table(['主方法','P6C 联合合格／2','set_01 联合合格／2','set_01 合格体型'],rows),
        f'相对 P8A_fixed，纯通用主臂新增合格体型 {len(added)}，失去合格体型 {len(lost)}。'+fixed_text,
        *( [table(['真实体型','2D 方案','起点','阶段','物理有解','有自交代理差距证据','冻结联合合格'],
                   diagnostic_rows)] if diagnostic_rows else []),
        decision,
    ]


def report_text(root,cases,protocol,protocol_hash,extension,controls,views,trajectory_table):
    main,diagnostic,bounds,pools = scores_summary(root,cases)
    control_evidence = control_table(root,controls,cases)
    proxy_note,proxy = proxy_table(root,cases)
    readings,readings_links = {},[]
    for source in SOURCES:
        readings[source],ref = source_readings(root,source,views[source])
        readings_links.append(ref)
    selection = table(['来源','体型','输入','CPU 终审','GPU 选择与轨迹'],[
        [*key,link(root,c.folder/'input-receipt.json','输入哈希'),link(root,c.folder/'score.json','独立评分'),
         ' · '.join(link(root,run['folder']/'sealed.json',variant) for variant,run in c.runs.items())]
        for key,c in cases.items()])
    return '\n\n'.join([
        '# P9A 可微 2 mm SDF 物理重定向存在性探针',
        '一件四腿桌，两个 RGB 来源、各两个目标体型。GPU 优化读取冻结运行时观测与数值 SDF。'
        'CPU 在纯起点 Top-1 与抛光终态封存后，检查原 CAD、可达接触、静力与独立意图。'
        '同一来源的两体型共用原三图，真实开发结果覆盖进入后端的 set_01。',
        f'最终协议 SHA-256 `{protocol_hash}`。'+ ' · '.join(link(root,root/name,label) for name,label in
             (('protocol.json','预注册协议'),('run.md','复跑命令'),('negative-controls.json','字节级负对照'))),
        '预运行域检查发现原 SDF 无法覆盖登记后撤范围。正式运行前以同一 CAD 在原格点上扩域。'
        f'XYZ 格点数为 {extension["dims_xyz"]}，域边界为 {extension["bounds_xyz_m"]} m。'
        f'重叠域抽查 {extension["original_lattice_samples_compared"]} 点，最大绝对差 '
        f'{1000*extension["overlap_max_abs_diff_m"]:.6f} mm。'
        f'扩域预计算耗时 {extension["total_seconds"]:.3f} s，单列于主臂墙时。'
        f' {link(root,root/"sdf-domain-extension.json","扩域与重叠抽查收据")} · '
        f'{link(root,root/"protocol.before-sdf-extension.json","扩域前协议快照")}',
        selection,
        '## 主臂与 P8A_fixed 增量',
        '裁决合格取 CPU 冻结收据，含严格证书、冻结意图、边界以及有在线计时的预算门。'
        '两条产品轨的物理、意图与联合结果独立列出。',
        main,
        'P8A_fixed 复现法向修正反事实。前端复用历史 DWPose、标定和运行时角色。',
        interventions(root,cases),
        '## 独立热启、重投影消融与四起点上界',
        '热启从 P8A_fixed 开始并独立计分。set_01 的两项消融与默认方案共用相机、接触、形体与 DWPose 像素，'
        '记录各自 Top-1 和 P5D 抛光。离线上界按四个纯种子裸输出的严格证书、封存意图与边界计数，预算单列。',
        diagnostic,
        wrist_evidence(root,cases),
        bounds,
        pools,
        '## 计时',
        '计费前端含归档的 DWPose、相机、融合与拟合和实测制备。GPU 纯池计费自进程墙时扣除有独立计时的热启。'
        '总计费含主臂 CPU 冻结评分，P7B 影子另列。离线上界和负对照在实际开销上与主交付预算分立。',
        *timing_table(cases,protocol),
        '## 冻结逐条款意图',
        '每格给出观测分档、冻结评分所用前倾角或两条最接近的身体轴，以及条款在严格／产品 A／产品 B 的状态。'
        'P6C 程序化图源与真实 set_01 各用自己的封存条款。'+' · '.join(readings_links),
        intent_table(root,cases,readings),
        '## 四接触、静力、原网格穿深与代理漏报',
        '接触单元格为几何状态与距离中位数（mm）。声明接触缺失会使严格支撑失败。'
        'CAD 深度基于精确穿越面上的采样和包含顶点，局部自交最大深度来自 P7B 影子测量。'
        '产品 A/B 的 LP 判定对应各自接触区域与支撑构造。',
        physics_table(root,cases),
        proxy_note,
        proxy,
        f'{link(root,PRE/"REPORT.md","P8A 只读尸检与 2 mm SDF 跨环境预检")} · '
        f'{link(root,P8A/"REPORT.md","P8A 封存报告与 P7B 证据")}',
        '## 同相机复查与全优化轨迹',
        f'![四案同相机三视角比较]({BOARD})',
        f'![分项损失和关键轨迹]({PLOT})',
        '轨迹窗口保留逐起点的双足最低点范围与前倾恢复，地面参考线处于 Z=0。负 SDF 表示深入家具。'
        'GPU 躯干角是轨迹诊断量，终验分档以冻结 CPU 证据为准。',
        trajectory_table,
        '## 防串线负对照',
        '同输入重放删除无效意图和替换为不可解析意图两种条件。逐文件核对纯起点、热启姿态及确定性轨迹，'
        '进程与每起点墙时独立保存。',
        control_evidence,
        f'{link(root,root/"verification/formal-start.json","运行锁与版本核验")} · '
        f'{link(root,root/"verification/sealed-replays.json","冻结对照复验")}',
        *verdict_text(cases,controls['passed']),
    ])+'\n'


def normalize_trace(matrix, columns, path):
    check(matrix.ndim==2 and matrix.shape[1]==len(columns) and len(matrix)>1
          and matrix.dtype.kind in 'fiu' and np.isfinite(matrix).all(), f'{path}: invalid trajectory matrix')
    cells = dict(zip(columns,matrix.T,strict=True))
    steps = cells['step']
    check(steps[0]==0 and np.all(np.diff(steps)>0) and np.all(steps==steps.astype(int)),
          f'{path}: invalid trajectory steps')
    return dict(step=steps,losses={name:cells[name] for name in LOSS_TERMS},
                **{name:cells[name] for name in TRACE_FIELDS})


def load_traces(run):
    seal = run['summary']['trace']
    check(seal['file']=='trace.npz', f'{run["folder"]}: unexpected trace output')
    path = sealed_file(run['folder']/'trace.npz',seal['sha256'])
    results = {}
    with np.load(path,allow_pickle=False) as archive:
        columns = archive['columns'].tolist()
        check(columns==seal['columns'] and len(set(columns))==len(columns)
              and {'step',*LOSS_TERMS,*TRACE_FIELDS} <= set(columns), f'{path}: unsealed trajectory columns')
        complete = {seed for seed,row in run['rows'].items() if row['status']=='completed'}
        check(set(archive.files)=={'columns',*complete}, f'{path}: incomplete trace inventory')
        for seed,row in run['rows'].items():
            if seed not in complete:
                continue
            trace = normalize_trace(archive[seed],columns,path)
            check(trace['step'][-1]==row['steps'] and trace['common_energy'][-1]==row['energy']
                  and trace['min_sdf_m'][-1]==row['metrics']['min_sdf_m'],
                  f'{path}: trajectory endpoint and ranking row differ ({seed})')
            results[seed] = trace
    return path,results


def trajectory_summary(root, cases, traces):
    rows = []
    for key,case in cases.items():
        for variant,(path,by_seed) in traces[key].items():
            for seed,trace in by_seed.items():
                run = case.runs[variant]
                left = 1000*trace['left_sole_min_z_m']
                right = 1000*trace['right_sole_min_z_m']
                pelvis = 1000*trace['pelvis_z_m']
                rows.append([*key,variant,seed,run['selected']==seed,len(trace['step']),
                             run['rows'][seed]['seed_grounding']['bilateral_planted'],
                             trace['lean_deg'][0].item(),trace['lean_deg'][-1].item(),
                             float(pelvis.max()-pelvis.min()),float(left.min()),float(left.max()),
                             float(right.min()),float(right.max()),float(1000*trace['min_sdf_m'].min()),
                             int((trace['out_of_grid_vertices']>0).sum()),
                             link(root,path,'完整轨迹')])
    return table(['来源','体型','方案','起点','纯池 Top-1','记录点','开局双足落地','起始前倾 °','最终前倾 °',
                  '骨盆 Z 全程幅度 mm','左足最低 Z min mm','左足最低 Z max mm','右足最低 Z min mm',
                  '右足最低 Z max mm','全程最小 SDF mm','越域记录点','证据'],rows)


def render_plot(cases,traces,protocol,destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(17,14),layout='constrained',facecolor='white')
    FigureCanvasAgg(fig)
    axes = fig.subplots(6,4,sharex='col')
    colors = dict(zip((*SEEDS,WARM),('#315cb8','#169172','#c06228','#884ea4','#69747f'),strict=True))
    series = ('common_energy','lean_deg','pelvis_z_m','left_sole_min_z_m','min_sdf_m')
    labels = ('Top-1 loss terms','Common energy','Torso lean (°)','Pelvis Z (mm)',
              'Sole clearance (mm)','Minimum CAD SDF (mm)')
    switch = protocol['gpu']['optimization']['stage_switch_step']
    for col,key in enumerate(CASES):
        case = cases[key]
        selected = case.runs[DEFAULT]['selected']
        _, data = traces[key][DEFAULT]
        if selected is not None:
            top = data[selected]
            for term,values in top['losses'].items():
                axes[0,col].plot(top['step'],values,linewidth=1.2,label=term)
        title = f'Selected {selected}' if selected else 'No eligible seed'
        axes[0,col].set_title(f'{key[0]} / {key[1]}\n{title}',weight='bold',fontsize=11)
        for seed,trace in data.items():
            color = colors[seed]
            style = '--' if seed==WARM else '-'
            weight = 2.0 if seed==selected else 1.15
            for row,metric in enumerate(series,1):
                scale = 1000 if metric.endswith('_m') else 1
                ax = axes[row,col]
                ax.plot(trace['step'], scale*trace[metric],color=color,linestyle=style,linewidth=weight,alpha=.88)
                if metric=='left_sole_min_z_m':
                    ax.plot(trace['step'], 1000*trace['right_sole_min_z_m'],color=color,linestyle=':',
                            linewidth=weight,alpha=.88)
        for row,ax in enumerate(axes[:,col]):
            if row in (0,1):
                ax.set_yscale('symlog',linthresh=1.e-3)
            if row in (4,5):
                ax.axhline(0,color='#677583',linewidth=.7)
            ax.axvline(switch,color='#adb7c4',linewidth=.75)
            ax.grid(True,linewidth=.5,alpha=.28)
            ax.tick_params(labelsize=8)
            if col==0:
                ax.set_ylabel(labels[row],fontsize=9)
        axes[-1,col].set_xlabel('Optimization step')
    handles, labels = next(((ax.lines[:len(LOSS_TERMS)],list(LOSS_TERMS)) for ax in axes[0] if ax.lines[0].get_label()=='cad'),
                           ([],[]))
    if handles:
        axes[0,-1].legend(handles,labels,ncols=2,fontsize=7,loc='upper right')
    handles = [Line2D([0],[0],color=color,label=seed.replace('seed_',''),
                      linestyle='--' if seed==WARM else '-') for seed,color in colors.items()]
    handles.append(Line2D([0],[0],color='#182433',label='Right sole',linestyle=':'))
    fig.legend(handles=handles,loc='outside lower center',ncols=len(handles),frameon=False,fontsize=9)
    fig.suptitle('P9A  |  Sealed default-variant optimization traces',weight='bold',fontsize=16)
    fig.savefig(destination,dpi=145,format='png')


def write_report(root):
    root = root.resolve(strict=True)
    checks = ['protocol.json','protocol.sha256','sdf-domain-extension.json','negative-controls.json']
    checks += [f'cases/{s}/{h}/score.json' for s,h in CASES]
    missing = [name for name in checks if not (root/name).is_file()]
    check(not missing,f'Waiting for final receipts: {missing}')
    protocol_hash = (root/'protocol.sha256').read_text(encoding='utf-8-sig').strip()
    protocol = read(sealed_file(root/'protocol.json',protocol_hash))
    extension = read(root/'sdf-domain-extension.json')
    check(extension['spacing_m']==protocol['gpu']['geometry']['expected_voxel_m']==.002
          and extension['sha256']==protocol['assets']['sdf_sha256'], 'Expanded SDF differs from the revised protocol')
    controls = read(root/'negative-controls.json')
    check(controls['protocol_sha256']==protocol_hash and set(controls['cases'])=={f'{s}/{h}' for s,h in CASES},
          'Negative control inventory differs from the registered cases')
    views = {source:history_views(source) for source in SOURCES}
    cases = {}
    for source,shape in CASES:
        case,inputs = read_case(root,source,shape,protocol,protocol_hash,controls['cases'][f'{source}/{shape}'])
        matching_cameras(case,inputs,views[source][1])
        cases[source,shape] = case
    traces = {key:{variant:load_traces(run) for variant,run in case.runs.items()}
              for key,case in cases.items()}
    text = report_text(root,cases,protocol,protocol_hash,extension,controls,views,
                       trajectory_summary(root,cases,traces))
    board,plot,report = (root/BOARD,root/PLOT,root/'REPORT.md')
    pending = [path.with_suffix(path.suffix+'.tmp') for path in (board,plot,report)]
    try:
        render_board(cases,views,pending[0])
        render_plot(cases,traces,protocol,pending[1])
        pending[2].write_text(text,encoding='utf-8')
        for path,target in zip(pending,(board,plot,report),strict=True):
            path.replace(target)
    finally:
        for path in pending:
            path.unlink(missing_ok=True)
    return report


def smoke():
    from tempfile import TemporaryDirectory

    clean = Endpoint(None,dict(strict='pass',strict_intent=True,qualified=True))
    failure = Endpoint(None,dict(strict='fail',strict_intent=False,qualified=False))
    physical_only = Endpoint(None,dict(strict='pass',strict_intent=False,qualified=False))
    cases = {key: Case(*key,Path('.'),{},failure,failure,
                        {DEFAULT:dict(selected='seed_0')},
                        {DEFAULT:{'seed_0':dict(raw=failure,polish=failure),WARM:dict(raw=failure)}},{})
             for key in CASES}
    check(grade(cases)[0]=='G3', 'Smoke: positive-control precedence')
    cases['p6c','neutral'].endpoints[DEFAULT]['seed_0']['raw'] = clean
    cases['p6c','short_slender'].endpoints[DEFAULT]['seed_0']['polish'] = clean
    check(grade(cases)[0]=='G3', 'Smoke: both controls require a common primary method')
    cases['p6c','short_slender'].endpoints[DEFAULT]['seed_0']['raw'] = clean
    check(grade(cases)[0]=='G4', 'Smoke: full diagnostic miss')
    cases['set_01','short_slender'].endpoints[DEFAULT][WARM]['raw'] = physical_only
    check(grade(cases)[0]=='G2', 'Smoke: warm physical pass remains diagnostic')
    cases['set_01','short_slender'].endpoints[DEFAULT]['seed_0']['polish'] = clean
    check(grade(cases)[0]=='G1', 'Smoke: pure primary strict and intent')
    with TemporaryDirectory() as directory:
        path = Path(directory)/'input.npz'
        arrays = dict(q=np.zeros((55,3),np.float32),t=np.zeros(3,np.float32),betas=np.zeros(10,np.float32),
                      K=np.broadcast_to(np.eye(3),(3,3,3)),R=np.broadcast_to(np.eye(3),(3,3,3)),
                      camera_t=np.zeros((3,3)),uv=np.zeros((3,55,2)),confidence=np.zeros((3,55)),
                      loo_reliability=np.zeros(55),tabletop_lo_xy=np.zeros(2),tabletop_hi_xy=np.ones(2),
                      tabletop_z=np.array(.75),warm_q=np.zeros((55,3),np.float32),warm_t=np.zeros(3,np.float32))
        arrays.update({part:np.array([i],np.int64) for i,part in enumerate(PARTS)})
        np.savez(path,**arrays)
        read_input(sealed_file(path,digest(path)))
        for fields in (dict(q=np.zeros((55,3),np.float64)), dict(loo_reliability=np.zeros(54))):
            np.savez(path,**(arrays|fields))
            try:
                read_input(path)
            except ValueError:
                pass
            else:
                raise AssertionError('Smoke: malformed numeric input accepted')
        columns = ('step',*LOSS_TERMS,*TRACE_FIELDS)
        matrix = np.ones((3,len(columns)),np.float32)
        matrix[:,0] = np.arange(3)
        trace_file = Path(directory)/'trace.npz'
        np.savez(trace_file,columns=np.asarray(columns),**{seed:matrix for seed in (*SEEDS,WARM)})
        run = dict(folder=Path(directory),
                   summary=dict(trace=dict(file=trace_file.name,sha256=digest(trace_file),columns=list(columns))),
                   rows={seed:dict(status='completed',steps=2,energy=1.,metrics=dict(min_sdf_m=1.))
                         for seed in (*SEEDS,WARM)})
        traces = {key:{DEFAULT:load_traces(run)} for key in CASES}
        image = Path(directory)/PLOT
        render_plot(cases,traces,dict(gpu=dict(optimization=dict(stage_switch_step=1))),image)
        check(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'),'Smoke: trajectory image invalid')
    print('P9A synthetic schema, G3→G1→G2→G4 precedence and plot smoke passed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Root of the completed P9A audit.')
    parser.add_argument('--require-complete',action='store_true',
                        help='Compatibility flag. Report generation always requires all final receipts.')
    parser.add_argument('--smoke',action='store_true',help='Run an isolated synthetic smoke without optimization.')
    args = parser.parse_args(argv)
    if args.smoke:
        smoke()
    elif args.output is None:
        parser.error('--output is required for report generation')
    else:
        print(write_report(args.output))


if __name__=='__main__':
    main()
