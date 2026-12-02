"""Report the paired P8A developer run from persisted runtime and score receipts."""
import argparse
import csv
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont


AUDIT = Path(__file__).resolve().parents[2]/'outputs'/'local_audit'
P6F = AUDIT/'p6f-real-ai-backend-20261202T011454Z-run'
REFERENCE = {
    'set_01': P6F/'set_01'/'slice',
    'p6c': AUDIT/'p6c-table-brace-closure-20261201T150227Z',
}
SHAPES = ('neutral','short_slender')
ARMS = ('baseline','new')
VIEWS = ('01_main','02_aux','03_aux')
TRACKS = ('a','b')
MEASURES = ('strict','track_a','track_b','a_intent','b_intent','a_joint','b_joint')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def optional_json(path):
    return read(path) if path.is_file() else None


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def local_id(value):
    if not isinstance(value,str) or not value or value in ('.','..') or Path(value).name!=value:
        raise ValueError(f'Expected a local candidate identifier, got {value!r}.')
    return value


@dataclass
class CaseReceipts:
    folder: Path
    online: dict | None
    ranked: list
    top4: list
    trials: dict
    offline: dict | None


def read_case(folder):
    sealed = optional_json(folder/'online-sealed.json')
    online = optional_json(folder/'online.json') or sealed
    if online is not None:
        check(set(online['arms'])==set(ARMS), f'{folder}: expected paired baseline and new arms.')
        if sealed:
            for k in ('arms','selected_sha256','charged_seconds'):
                check(online[k]==sealed[k], f'{folder}: {k} changed after online selection.')
    offline = optional_json(folder/'offline.json')
    hashes = {r['candidate_id']:r['sha256'] for r in offline['rows']} if offline else {}
    pool = optional_json(folder/'pool.json')
    if pool is None:
        return CaseReceipts(folder,online,[],[],{},offline)
    ranked = sorted(pool['rows'],key=lambda r:r['rank'])
    ids = {local_id(r['candidate_id']) for r in ranked}
    check(len(ids)==24 and [r['rank'] for r in ranked]==list(range(1,25)),
          f'{folder}: expected 24 distinct ranked candidates.')
    top4 = [local_id(k) for k in pool['top4']]
    check(len(top4)==len(set(top4)) and len(top4)<=4 and set(top4)<=ids,f'{folder}: invalid top four.')
    trials = {}
    for item in ranked:
        key = item['candidate_id']
        path = folder/'candidates'/key/'trial.json'
        if key in hashes:
            check(digest(path)==hashes[key],f'{path}: offline receipt changed.')
        trial = optional_json(path)
        if trial is None:
            continue
        check(trial['candidate_id']==key, f'{path}: trial ID differs from pool.')
        if 'initial_pose_sha256' in trial:
            check(trial['initial_pose_sha256']==item['pose_sha256'], f'{path}: different seed pose.')
        intent = optional_json(path.with_name('intent.json'))
        if intent is not None:
            check(intent['candidate_id']==key,f'{path}: intent ID differs from trial.')
            if online and 'independent_intent_sha256' in online:
                check(intent['intent_sha256']==online['independent_intent_sha256'],f'{path}: different score input.')
            trial['independent'] = intent['score']
        trials[key] = trial
    return CaseReceipts(folder,online,ranked,top4,trials,offline)


def read_cases(root):
    return {(s,h):read_case(root/s/h) for s in REFERENCE for h in SHAPES}


def online_attempts(case):
    """Keep the online runtime endpoints separate from offline replay."""
    online = case.online or {}
    runtime = online.get('arms',{}).get('new',{})
    rows = {r['name']:r for r in runtime.get('candidates',[])}
    scores = online.get('top4_scores',{})
    return {cid:dict(runtime=rows.get(cid,{}),independent=scores.get(cid)) for cid in case.top4}


def fully_scored(case):
    return (case.online is not None and 'comparison' in case.online and case.offline is not None
            and len(case.ranked)==24 and len(case.trials)==24
            and all('independent' in trial for trial in case.trials.values()))


def trial_measure(trial, key):
    if key in ('a_intent','b_intent','a_joint','b_joint'):
        score = trial.get('independent') or {}
        if score.get('independent_intent') in ('no_candidate','unscored'):
            return None
        return score.get(key)
    runtime = trial.get('runtime') or {}
    if key=='strict':
        status = (runtime.get('final') or {}).get('strict')
        return None if status is None else status=='pass'
    return runtime.get(key)


def pool_yield(case, ids, key):
    """Return passed and measured counts. Absent trials and absent scores stay unknown."""
    measured = [trial_measure(case.trials.get(cid,{}),key) for cid in ids]
    return sum(v is True for v in measured),sum(v is not None for v in measured)


def online_delivery(online, arm, track):
    score = online['comparison'][arm]
    runtime = online['arms'][arm]
    return bool(score[f'{track}_joint'] and runtime.get('first_failed_layer') is None
                and not arm_over_budget(online,arm))


def arm_over_budget(online, arm):
    runtime = online['arms'][arm]
    return (runtime.get('search_group_deadline_exceeded',False)
            or online['charged_seconds'][arm]>runtime['search_group_seconds'])


def verify_final_receipts(root, cases):
    required = ('protocol.json','protocol.sha256','features.csv','physics.csv','intent.csv',
                'source-blocks.json')
    missing = [name for name in required if not (root/name).is_file()]
    waiting = [f'{s}/{h}' for (s,h),case in cases.items() if not fully_scored(case)]
    check(not (missing or waiting), f'Awaiting final P8A receipts. Files {missing}, cases {waiting}.')
    protocol_hash = digest(root/'protocol.json')
    check((root/'protocol.sha256').read_text().strip()==protocol_hash,'Protocol seal mismatch.')
    export_ids = set()
    for (source,shape),case in cases.items():
        folder = case.folder
        pool = read(folder/'pool.json')
        online = case.online
        marker = read(folder/'online-complete.json')
        check(marker['sha256']==digest(folder/'online-sealed.json'),f'{folder}: invalid online seal.')
        check(all(r['protocol_sha256']==protocol_hash for r in (pool,online,marker,case.offline)),
              f'{folder}: incompatible protocol seal.')
        ids = set(case.trials)
        check(len(case.offline['rows'])==24 and {r['candidate_id'] for r in case.offline['rows']}==ids,
              f'{folder}: offline seal does not cover the full pool.')
        eligible = [r['candidate_id'] for r in case.ranked if not (r['excluded'] or r['duplicate_of'])]
        check(case.top4==eligible[:4],f'{folder}: eligible rank prefix changed.')
        check(pool['top4_pose_sha256']=={r['candidate_id']:r['pose_sha256'] for r in case.ranked
                                       if r['candidate_id'] in case.top4},f'{folder}: invalid Top4 hashes.')
        attempts = [r['name'] for r in online['arms']['new']['candidates']]
        check(attempts==case.top4[:len(attempts)],f'{folder}: online attempts differ from the sealed order.')
        check(set(online['top4_scores'])<=set(attempts),f'{folder}: invalid online Top4 score IDs.')
        for arm in ARMS:
            runtime = online['arms'][arm]
            check(runtime.get('selected_sha256')==online['selected_sha256'][arm],
                  f'{folder}: selected hash mismatch.')
            check(online['charged_seconds'][arm]==runtime['cost']['runtime_wall_s']
                  +runtime.get('shared_registration_reserved_s',0.),f'{folder}: arm charge mismatch.')
        expected_intent = (read(P6F/'delivery.json')['slots'][source]['sealed_intent_sha256'] if source=='set_01'
                           else read(REFERENCE[source]/'run.json')['independent_intent_sha256'])
        check(online['independent_intent_sha256']==expected_intent,f'{folder}: unexpected independent intent.')
        control = read(folder/'negative-control.json')
        check(control['passed'] and control['pool_sha256']==digest(folder/'pool.json'),
              f'{folder}: incomplete intent-blind ranking control.')
        for entry in case.offline['rows']:
            cid = entry['candidate_id']
            record = case.trials[cid]
            check(record['protocol_sha256']==protocol_hash
                  and record['state']==entry['state'] and record['origin']==entry['origin'],
                  f'{folder}/{cid}: inconsistent offline record.')
            if record['origin']=='reused_online':
                online_record = read(folder/'online-candidates'/f'{cid}.json')
                check(all(record.get(k)==online_record.get(k) for k in
                          ('initial_pose_sha256','final_sha256','state','runtime'))
                      and {k:v for k,v in record['independent'].items() if k!='evidence'}
                      ==online['top4_scores'][cid],
                      f'{folder}/{cid}: reused endpoint differs from the online trial.')
        export_ids.update(f'{source}/{shape}/{cid}' for cid in ids)
    for filename in ('features.csv','physics.csv','intent.csv'):
        with (root/filename).open(encoding='utf-8-sig',newline='') as stream:
            ids = [row['candidate_id'] for row in csv.DictReader(stream)]
        check(len(ids)==len(export_ids) and set(ids)==export_ids,f'{filename}: incomplete candidate inventory.')
    return read(root/'protocol.json'),protocol_hash


def history_views(source):
    folder = REFERENCE[source]
    lock = read(folder/'input-lock.json')
    kit = Path(lock['kit'])
    check(digest(kit/'kit.lock.json')==lock['kit_sha256'],f'{source}: kit lock mismatch.')
    camera_file = (folder/'neutral'/'A_single'/'effective-cameras.json'
                   if source=='set_01' else kit/'kit.lock.json')
    cameras = read(camera_file)
    if source=='p6c':
        cameras = cameras['cameras']
    check([c['id'] for c in cameras]==list(VIEWS),f'{source}: view order mismatch.')
    images = {}
    for filename, expected in lock['images'].items():
        path = Path(filename)
        check(digest(path)==expected, f' RGB identity changed: {path}')
        images[path.stem] = path
    check(set(images)==set(VIEWS), f'{source}: invalid input RGB inventory.')
    return lock,cameras,images,camera_file


def historical_results():
    rows = []
    for source,folder in REFERENCE.items():
        for shape in SHAPES:
            method = folder/shape/'A_clean_multi'
            row,score = read(method/'runtime.json'),read(method/'scored.json')
            rows.append([source,shape,row.get('selected'),*scores(score),
                         row.get('first_failed_layer') or '通过'])
    return rows


def value(x):
    if x is None:
        return 'N/A'
    if isinstance(x,bool):
        return '是' if x else '否'
    if isinstance(x,float):
        return f'{x:.3f}'
    if isinstance(x,(dict,list)):
        return json.dumps(x,ensure_ascii=False,separators=(',',':'))
    return str(x)


def table(headers,rows):
    def row(items):
        check(len(items)==len(headers),'Table column count mismatch.')
        return '| '+' | '.join(value(v).replace('|','／').replace('\n',' ') for v in items)+' |'
    return '\n'.join([row(headers),row(['---']*len(headers)),*(row(items) for items in rows)])


def link(folder,file,label):
    return f'[{label}]({Path(os.path.relpath(file,folder)).as_posix()})'


def scores(score):
    return [score.get(k) for k in ('strict','a_physical','b_physical','a_intent','b_intent','a_joint','b_joint')]


SCORE_COLUMNS = ('严格证书','物理 A','物理 B','意图 A','意图 B','联合 A','联合 B')


def describe_online(cases):
    rows = []
    for (source,shape),case in cases.items():
        for arm in ARMS:
            online = case.online or {}
            runtime = online.get('arms',{}).get(arm) or {}
            score = (online.get('comparison') or {}).get(arm) or {}
            attempted = runtime.get('candidates')
            candidates = None if attempted is None else sum('pose_sha256' in c for c in attempted)
            final = None if attempted is None else sum('final' in c for c in attempted)
            reason = runtime.get('first_failed_layer')
            rows.append([source,shape,arm,candidates,final,runtime.get('selected'),*scores(score),
                         *(online_delivery(online,arm,t) for t in TRACKS),
                         online['charged_seconds'][arm],reason or '通过'])
    return table(['来源','体型','线上臂','进漏斗','已终验','选中 ID',*SCORE_COLUMNS,
                  '线上交付 A','线上交付 B','计费 s','运行时首个失败'],rows)


def online_state(row):
    if not row or row.get('failure')=='group_budget_exhausted':
        return 'not_run'
    if row.get('failure')=='boundary_funnel':
        return 'funnel_reject'
    if row.get('timed_out'):
        return 'timed_out'
    if 'final' in row:
        return 'completed_physical_pass' if row['track_a'] or row['track_b'] else 'completed_physical_failure'
    return row.get('failure','not_run')


def describe_online_top4(root,cases):
    rows = []
    for (source,shape),case in cases.items():
        for cid,attempt in online_attempts(case).items():
            runtime,score = attempt['runtime'],attempt['independent'] or {}
            record_path = case.folder/'online-candidates'/f'{cid}.json'
            record = optional_json(record_path) or {}
            rows.append([source,shape,link(root,record_path,cid) if record else cid,
                         case.online['arms']['new'].get('selected')==cid,
                         online_state(runtime),runtime.get('failure'),runtime.get('timed_out'),
                         record.get('search_allowance_s'),runtime.get('search_s'),runtime.get('elapsed_until_candidate_s'),
                         (runtime.get('final') or {}).get('strict'),runtime.get('track_a'),runtime.get('track_b'),
                         *(score.get(k) for k in ('a_intent','b_intent','a_joint','b_joint'))])
    return table(['来源','体型','封存 Top4 ID','选中','实际终态','失败','候选超时','获配搜索 s',
                  '实际搜索 s','累计墙时 s',*SCORE_COLUMNS],rows)


def describe_pool(cases):
    rows = []
    for (source,shape),case in cases.items():
        for scope,trials in [('线上 Top4',online_attempts(case)),
                             ('离线 Top4',{cid:case.trials[cid] for cid in case.top4}),
                             ('离线全池',case.trials)]:
            measures = []
            for key in MEASURES:
                measured = [trial_measure(t,key) for t in trials.values()]
                measures.append(f'{sum(v is True for v in measured)}/{sum(v is not None for v in measured)}')
            rows.append([source,shape,scope,len(trials),*measures])
    return table(['来源','体型','范围','登记候选',*(f'{column} 过/测' for column in SCORE_COLUMNS)],rows)


def describe_timing(cases):
    online_rows,offline_rows = [],[]
    for (source,shape),case in cases.items():
        for arm,runtime in case.online['arms'].items():
            cost = runtime['cost']
            attempts = runtime['candidates']
            online_rows.append([source,shape,arm,cost['runtime_wall_s'],
                                runtime.get('shared_registration_reserved_s',0.),case.online['charged_seconds'][arm],
                                cost.get('pool_generation_rank_s'),
                                sum(r.get('search_s',0.) for r in attempts),
                                sum(r.get('timed_out',False) for r in attempts),
                                arm_over_budget(case.online,arm),
                                case.online['comparison'][arm].get('seconds')])
        pool = read(case.folder/'pool.json')
        trials = list(case.trials.values())
        states = ('geometrically_excluded','funnel_reject','not_run','timed_out',
                  'completed_physical_failure','completed_physical_pass')
        offline_rows.append([source,shape,pool['unique_pose_count'],sum(bool(r['duplicate_of']) for r in case.ranked),
                             sum(not r['features']['domain_admissible'] for r in case.ranked),
                             len(case.top4),*(sum(r['state']==s for r in trials) for s in states),
                             sum(r['origin']=='reused_online' for r in trials),case.offline['elapsed_s'],
                             sum(r.get('seconds') or 0. for r in case.offline['rows']),
                             sum(r['independent'].get('seconds',0.) for r in trials
                                 if r['origin']!='reused_online')])
    return [
        table(['来源','体型','臂','运行墙时 s','共享配准补计 s','计费 s','建池排序 s','候选搜索合计 s',
               '候选超时数','整臂越预算','选中项独立评分 s'],online_rows),
        table(['来源','体型','全池唯一姿态','排名重复项','条件可达域不满足','Top4 准入','几何排除','漏斗拒绝','未运行',
               '候选超时','完成物理失败','完成物理通过','复用线上','离线封存墙时 s',
               '新做候选已计 s','非复用独立评分 s'],offline_rows),
    ]


def independent_layer(score, track):
    if score.get('independent_intent')!='scored':
        return '无终态' if score.get('independent_intent')=='no_candidate' else '未评分'
    physical = score[f'{track}_physical']
    intent = score[f'{track}_intent']
    if physical and intent:
        return '物理与意图均通过'
    if not physical and not intent:
        return '物理与意图均失败'
    return '意图失败' if physical else '物理失败'


def describe_verdict(cases, search_limit):
    layers,diagnoses,opportunities = [],[],[]
    for (source,shape),case in cases.items():
        online = case.online
        live = online_attempts(case)
        selected = online['arms']['new'].get('selected')
        for arm in ARMS:
            runtime = online['arms'][arm]
            score = online['comparison'][arm]
            layers.append([source,shape,arm,runtime['image_gate'],runtime.get('first_failed_layer') or '通过',
                           *(independent_layer(score,t) for t in TRACKS)])
        for track in TRACKS:
            for metric in (f'track_{track}',f'{track}_joint'):
                live_hits = [cid for cid,item in live.items() if trial_measure(item,metric) is True]
                offline_hits = [r['candidate_id'] for r in case.ranked
                                if trial_measure(case.trials[r['candidate_id']],metric) is True]
                top4_hits = [cid for cid in offline_hits if cid in live]
                ranked_out_hits = [cid for cid in offline_hits if cid not in live]
                selected_row = live.get(selected,{})
                verdict = []
                if selected in live_hits:
                    verdict.append('选中终态命中')
                elif live_hits:
                    verdict.append('终态选择落差：线上已有命中')
                else:
                    verdict.append('实际线上 Top4 无命中')
                for cid in top4_hits:
                    if cid in live_hits:
                        continue
                    runtime = live[cid]['runtime']
                    record = optional_json(case.folder/'online-candidates'/f'{cid}.json') or {}
                    allowance = record.get('search_allowance_s')
                    if (runtime.get('failure')=='group_budget_exhausted'
                            or (not runtime and any(item['runtime'].get('failure')=='group_budget_exhausted'
                                                   for item in live.values()))):
                        reason = '整臂预算未入场'
                    elif runtime.get('timed_out'):
                        reason = ('整臂余量截短' if allowance is not None and allowance<search_limit
                                  else '线上候选搜索超时')
                    else:
                        reason = '离线终态变化，原因未归因'
                    verdict.append(f'{cid}：{reason}')
                if not top4_hits and ranked_out_hits:
                    verdict.append('候选排序覆盖落差：同批离线命中仅在 Top4 外')
                if not offline_hits:
                    verdict.append('离线全池无命中')
                if arm_over_budget(online,'new'):
                    verdict.append('新臂整臂越预算')
                if trial_measure(selected_row,metric) is True and (selected_row['runtime'].get('timed_out')):
                    verdict.append('选中终态来自候选超时截点')
                opportunities.append([source,shape,metric,live_hits or None,top4_hits or None,
                                      ranked_out_hits or None,'；'.join(verdict)])
                if metric!=f'{track}_joint':
                    continue
                offline_physical = any(r['independent'].get(f'{track}_physical') for r in case.trials.values())
                if online_delivery(online,'new',track):
                    diagnosis = '线上已交付'
                elif arm_over_budget(online,'new'):
                    diagnosis = '整臂预算未满足'
                elif live_hits and selected not in live_hits:
                    diagnosis = '终态选择落差'
                elif top4_hits and not live_hits:
                    diagnosis = '同 ID 的离线终态才联合通过'
                elif ranked_out_hits and not live_hits:
                    diagnosis = '离线联合命中仅在 Top4 外'
                elif offline_physical:
                    diagnosis = '离线有物理解，未观察到联合交付'
                else:
                    diagnosis = '全池未观察到物理解'
                diagnoses.append([source,shape,track.upper(),online_delivery(online,'baseline',track),
                                  online_delivery(online,'new',track),diagnosis])
    return [
        table(['来源','体型','臂','图像门','线上运行层','独立终验 A','独立终验 B'],layers),
        table(['来源','体型','轨','基线交付','新臂交付','新臂判定'],diagnoses),
        table(['来源','体型','指标','实际线上 Top4 命中','离线 Top4 命中','离线 Top4 外命中','观察'],opportunities),
    ]


def stage_fields(stage):
    physical = stage.get('physical') or {}
    cad,fold,support = (physical.get(k,{}) for k in ('cad','self_intersection','support'))
    feet = {r['body_part']:r for r in physical.get('contacts',[]) if r['surface']=='ground'}
    return dict(strict=physical.get('strict'),checks=physical.get('checks'),
                left_sole_mm=feet.get('left_sole',{}).get('p50_distance_mm'),
                right_sole_mm=feet.get('right_sole',{}).get('p50_distance_mm'),
                left_sole_status=feet.get('left_sole',{}).get('status'),
                right_sole_status=feet.get('right_sole',{}).get('status'),
                ground_min_mm=physical.get('ground_min_mm'),
                cad_pairs=cad.get('surface_pair_count',physical.get('cad_pairs')),
                inside_body_vertices=cad.get('inside_body_vertices'),
                inside_cad_vertices=cad.get('inside_cad_vertices'),
                inside_vertices=physical.get('inside_vertices'),
                self_pairs=fold.get('new_pair_count',physical.get('self_pairs')),
                lp_status=support.get('status'),lp_reason=support.get('reason'),
                lp_max_wrench_residual=support.get('max_wrench_residual'),
                lp_normal_load_fractions=support.get('normal_load_fractions'),
                max_depth_mm=stage.get('max_depth_mm'),forward_lean_deg=stage.get('forward_lean_deg'),
                directions=stage.get('directions'),wrist_reprojection_px=stage.get('wrist_reprojection_px'))


def intent_issues(score, track):
    evidence = score.get('evidence') or {}
    intent = evidence.get(f'track_{track}',{}).get('intent',{})
    return {row['id']:{key:row[key] for key in ('mismatch','unknown','source_unreadable') if row.get(key)}
            for row in intent.get('readings',[])}


def describe_selected_telemetry(root,cases):
    physical_rows,intent_rows = [],[]
    for (source,shape),case in cases.items():
        for arm in ARMS:
            name = case.online['arms'][arm].get('selected')
            if not name:
                continue
            file = case.folder/'online-candidates'/f'{local_id(name)}.json'
            trial = read(file)
            for stage in ('raw','initial','final'):
                fields = stage_fields(trial['telemetry'][stage])
                physical_rows.append([source,shape,arm,stage,link(root,file,name),
                                      fields['left_sole_mm'],fields['right_sole_mm'],fields['ground_min_mm'],
                                      fields['cad_pairs'],fields['self_pairs'],fields['lp_status'],
                                      fields['lp_reason'],fields['max_depth_mm']])
            score = case.online['comparison'][arm]
            evidence = score.get('evidence') or {}
            track_lp = [(evidence.get(f'track_{track}',{}).get('support',{}).get('equilibrium') or {}).get('status')
                        for track in TRACKS]
            intent_rows.append([source,shape,arm,*(intent_issues(score,t) for t in TRACKS),
                                *track_lp,
                                trial['telemetry']['final']['forward_lean_deg'],
                                link(root,case.folder/'online.json','独立评分')])
    return [
        table(['来源','体型','臂','姿态阶段','回执','左足 p50 mm','右足 p50 mm','全身最低点 mm',
               'CAD 面对','新增自交对','严格支撑','支撑／LP 原因','局部最大深度 mm'],physical_rows),
        table(['来源','体型','臂','A 意图不符／未知／源不可读','B 意图不符／未知／源不可读',
               'A 支撑 LP','B 支撑 LP','终态前倾 °','证据'],intent_rows),
    ]


def candidate_csv(cases, path):
    records = []
    for (source,shape),case in cases.items():
        for item in case.ranked:
            cid = item['candidate_id']
            trial = case.trials.get(cid,{})
            runtime = trial.get('runtime') or {}
            row = dict(source=source,shape=shape,rank=item['rank'],candidate_id=cid,top4=cid in case.top4,
                       duplicate_of=item.get('duplicate_of'),excluded=item.get('excluded'),
                       pose_sha256=item.get('pose_sha256'),origin=trial.get('origin'),
                       state=trial.get('state'),final_sha256=trial.get('final_sha256'),failure=runtime.get('failure'),
                       iterations=runtime.get('iterations'),accepted_steps=runtime.get('accepted_steps'),
                       timed_out=runtime.get('timed_out'),search_s=runtime.get('search_s'),
                       search_allowance_s=trial.get('search_allowance_s'),
                       trial_receipt=f'{source}/{shape}/candidates/{cid}/trial.json',
                       score_receipt=f'{source}/{shape}/candidates/{cid}/intent.json',
                       independent_physical_a=trial['independent'].get('a_physical'),
                       independent_physical_b=trial['independent'].get('b_physical'))
            for metric in MEASURES:
                row[metric] = trial_measure(trial,metric)
            for stage,telemetry in trial.get('telemetry',{}).items():
                row.update({f'{stage}.{key}':v for key,v in stage_fields(telemetry).items()})
            row.update({f'{track}.intent_issues':intent_issues(trial['independent'],track) for track in TRACKS})
            for name,v in (item.get('features') or {}).items():
                row['feature.'+name] = v
            row = {k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()}
            records.append(row)
    if records:
        fields = list(dict.fromkeys(k for row in records for k in row))
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    return len(records)


def selected_pose(case,arm,suffix):
    if not case.online:
        return None,None
    runtime = case.online['arms'][arm]
    name = runtime.get('selected')
    if not name:
        return None,None
    name = local_id(name)
    path = case.folder/arm/f'{name}-{suffix}.npz'
    check(path.is_file(),f'Selected pose file missing: {path}')
    trial = read(case.folder/'online-candidates'/f'{name}.json')
    check(digest(path)==trial['pose_file_sha256'][suffix],f'Pose file hash mismatch: {path}')
    from .body import load_shape_pose
    from .p4_stage2_pilot import _pose_sha

    q,t,betas = load_shape_pose(path)
    if suffix=='final':
        expected = case.online['selected_sha256'][arm]
    else:
        selected = next(c for c in runtime['candidates'] if c['name']==name)
        expected = selected.get('pose_sha256')
    if expected:
        check(_pose_sha(q,t)==expected,f'Pose hash mismatch: {path}')
    if 'betas' in runtime:
        import numpy as np

        check(np.allclose(betas,runtime['betas'],rtol=0.,atol=1e-7),f'Body shape mismatch: {path}')
    return path,name


def render_boards(cases, destination):
    from .p5b_e2e import _render_pose
    from .p6b_kit import table_inputs

    model,cad,assets = table_inputs()
    scene = SimpleNamespace(cad=cad)
    width,height = 280,210
    row_h = height+28
    board_size = (width*5,54+row_h*len(REFERENCE)*len(VIEWS))
    source_inputs = {s:history_views(s) for s in REFERENCE}
    columns = [(s,a) for s in SHAPES for a in ARMS]
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=12)
    cameras_used = {}
    for source,(lock,cameras,images,camera_file) in source_inputs.items():
        check(assets==lock['assets'], f'{source}: render CAD/model identity mismatch.')
        for shape,arm in columns:
            file = cases[source,shape].folder/arm/'effective-cameras.json'
            if source=='set_01':
                check(read(file)==cameras,f'{file}: arm camera differs from locked reference.')
        cameras_used[source] = dict(camera_file=str(camera_file),camera_sha256=digest(camera_file),
                                    rgb_sha256={k:digest(v) for k,v in images.items()},assets=assets)
    for suffix in ('start','final'):
        board = Image.new('RGB',board_size,'#18232b')
        draw = ImageDraw.Draw(board)
        draw.text((8,5),f'P8A  /  selected {suffix} poses',font=font,fill='white')
        for col,title in enumerate(['Input RGB',*(f'{h}  /  {a}' for h,a in columns)]):
            draw.text((width*col+8,31),title,font=font,fill='#dce7ec')
        for i,(source,(_,cameras,images,_)) in enumerate(source_inputs.items()):
            poses = [selected_pose(cases[source,h],a,suffix) for h,a in columns]
            for j,camera in enumerate(cameras):
                v = camera['id']
                y = 54+(3*i+j)*row_h
                draw.text((8,y+4),f'{source}  /  {v}',font=font,fill='white')
                with Image.open(images[v]) as rgb:
                    check(rgb.size==(camera['width'],camera['height']),f'{source}/{v}: RGB frame mismatch.')
                    board.paste(rgb.convert('RGB').resize((width,height),Image.Resampling.LANCZOS),(0,y+26))
                for col,((h,a),(pose,name)) in enumerate(zip(columns,poses,strict=True),1):
                    case = cases[source,h]
                    x = col*width
                    if pose is None:
                        draw.text((x+8,y+95),'no selected pose',font=font,fill='#eab990')
                        continue
                    score = (case.online.get('comparison') or {}).get(a) or {}
                    short = name.removeprefix('coupled_palm_foot_p8a_')
                    caption = f"{short}  |  strict {score.get('strict','N/A')}"
                    draw.text((x+5,y+5),caption,font=small,fill='white')
                    img = _render_pose(pose,scene,camera,model)
                    board.paste(img.resize((width,height),Image.Resampling.LANCZOS),(x,y+26))
        board.save(destination/f'comparison-{suffix}.jpg',quality=93)
    (destination/'render-inputs.json').write_text(json.dumps(cameras_used,indent=2)+'\n',encoding='utf-8')


def group_delivery(root,cases):
    path = P6F/'delivery.json'
    check(digest(path)==read(P6F/'completion.json')['delivery_sha256'],'P6F delivery seal mismatch.')
    delivery = read(path)
    registered = delivery['registered']
    check(registered==3 and set(delivery['slots'])=={'set_01','set_02','set_03'},'Unexpected P6F denominator.')
    rows = []
    for source in delivery['slots']:
        if source=='set_01':
            outcomes = [all(online_delivery(cases[source,h].online,arm,t) for h in SHAPES)
                        for arm in ARMS for t in TRACKS]
            rows.append([source,'P8A 进入后端',*outcomes])
        else:
            archived = P6F/source/'slice'/'run.json'
            original = [r for r in read(archived)['rows'] if r['arm']=='A_clean_multi']
            check(len(original)==len(SHAPES) and {r['shape'] for r in original}==set(SHAPES)
                  and all(r['image_gate']=='reject' and r['first_failed_layer']=='image_gate'
                          and not r['score']['a_joint'] and not r['score']['b_joint'] for r in original),
                  f'{source}: archived frontend rejection differs.')
            rows.append([source,link(root,archived,'沿用 P6F 图像门拒收'),False,False,False,False])
    summary = [f'{sum(r[column] for r in rows)}/{registered}' for column in range(2,6)]
    rows.append(['同组两体型均交付','三组登记分母',*summary])
    return [
        f'P6F 原图像门通过 {delivery["gate_pass"]}/{registered}。set_01 是本轮唯一进入后端的真实图源。'
        '同一图源的两种体型均联合通过，才计入该组对应臂和轨的交付数。'
        f' {link(root,path,"P6F 封存交付收据")}',
        table(['真实组','来源','基线 A','基线 B','新臂 A','新臂 B'],rows),
    ]


def report_parts(root,cases,protocol,protocol_hash):
    timing = protocol['timing']['online_seconds']
    backend = protocol['backend']
    search_limit = backend['search_soft_seconds']
    chronological = (max((case.folder/'offline.json').stat().st_mtime_ns for case in cases.values())
                     <= min((case.folder/'candidates'/cid/'intent.json').stat().st_mtime_ns
                            for case in cases.values() for cid in case.trials))
    chronology = ('四案物理终态收据全部封存后才写入首份逐候选独立意图收据，文件时间顺序与协议一致。'
                  if chronological else '文件时间无法确认全局物理封存先于首份独立评分，须复核阶段执行日志。')
    verdict,diagnoses,opportunities = describe_verdict(cases,search_limit)
    timing_online,timing_offline = describe_timing(cases)
    stage_physical,stage_intent = describe_selected_telemetry(root,cases)
    history = historical_results()
    pair_checks = [[s,h,*(cases[s,h].online['same_condition_baseline'][key] for key in
                          ('selected_matches','sha_matches','scores_match'))] for s,h in cases]
    intent_hashes = [[s,next(cases[s,h].online['independent_intent_sha256'] for h in SHAPES)] for s in REFERENCE]
    verification_path = root/'verification.json'
    verification = optional_json(verification_path) or {}
    checks = []
    suites = verification.get('unit_suites',{})
    if suites:
        total = sum(s['tests'] for s in suites.values())
        passed = sum(s['tests'] for s in suites.values() if s['status']=='OK')
        checks.append(f'运行源码封存核验的单测通过 {passed}/{total}。 {link(root,verification_path,"核验回执")}')
    return [
        '# P8A 联合可达性候选池 · 四案配对报告',
        '一件四腿桌，两个独立 RGB 来源，每个来源两个目标体型。两臂均从原始三图冷启动 DWPose、三角化和目标体型拟合。'
        '基线使用 A_clean_multi，新臂从每案 24 个候选中按封存排名选最多四个几何合格且姿态唯一的候选。'
        f' 每个冷启动臂预算 {timing:g} s，每个候选最多 {backend["iterations"]} 轮、搜索软预算 {search_limit:g} s。',
        f'协议 SHA-256 `{protocol_hash}`。 {link(root,root/"protocol.json","封存协议")} · '
        f'{link(root,root/"run.md","复跑命令")} · {link(root,root/"source-blocks.json","图源分组声明")}',
        *checks,
        '## 真实开发组交付',
        *group_delivery(root,cases),
        '## 线上配对与实际 Top4',
        '物理、意图和联合 A/B 列直接使用独立评分收据。线上交付还要求运行臂通过且整臂未越截止时间。'
        '物理 A 沿用严格原网格证书及面积、净空和支撑要求，物理 B 使用现行局部浅压规则复核声明接触。'
        '物理或意图有有效终态才有实测。计费取 `online.charged_seconds`，包含原共享配准耗时的补计。',
        describe_online(cases),
        '下表只读线上运行候选和 `top4_scores` 中的当时终态。未入场、漏斗拒绝和超时截点均按实际记录呈现。',
        describe_online_top4(root,cases),
        '## 离线候选收益',
        '每格为通过数 / 实测数。登记数含缺少可测终态的候选，离线全池含重复设计行。'
        '离线 Top4 使用相同的候选 ID。只有符合原协议的线上结果才复用。候选超时后保存的终态仍可测量，超时状态见下表和逐候选账本。',
        describe_pool(cases),
        '## 独立终验与失败层',
        '独立终验逐轨并列物理与冻结意图。终态选择落差要求实际线上终态中已有另一项命中。'
        '排序覆盖只比较相同离线预算下的 Top4 与全池。线上与离线同 ID 的命中差异结合预算记录判断，'
        '候选超时只表明该次搜索被截断。',
        verdict,
        diagnoses,
        opportunities,
        chronology+' 四案均有隐藏和替换意图的负对照收据，复核了候选姿态、特征与排名。',
        '## 时间、不可入场与复用',
        '线上配准补计取原共享配准时间减本次回放时间的正差。候选搜索秒数可超过软上限，候选超时与整臂越限分别记录。'
        '条件可达域为排名诊断项，几何排除和漏斗拒绝按各自收据统计。'
        '离线封存墙时为各案收据所记该次执行的墙时。非复用独立评分秒数按收据求和。',
        timing_online,
        timing_offline,
        '## 足底、碰撞、支撑与意图遥测',
        '原始起姿、清理后起姿与终态均保存遥测。原始起姿收据以汇总证书记录地面、碰撞和检查状态。'
        '足底 p50 为各足底样本到地面的距离中位数。局部最大深度为影子自交测量。'
        '严格支撑状态包含声明接触检查，原因为 `declared_support_contact_missing` 时表示声明承重点缺失。'
        '支撑 LP 沿用既定接触、摩擦和静态平衡约束。方向用度，逐视角双腕重投影用像素。完整方向、像素与 LP 证据见终态回执和账本。',
        stage_physical,
        stage_intent,
        '## P6C 程序化对照与 P6F 同条件基线',
        'P6C 的 neutral 与 short_slender 是同一组三图的两个结果。该图源使用自己的封存意图，要求双掌和双足承重、'
        '双前臂向前、右上臂向右。真实 set_01 要求双掌接触与双足承重，掌部载荷未知，并要求躯干前倾和双上臂、双前臂向下。'
        '因此按来源解释两组意图通过率。P6C 的两项结果单列于线上表和历史表，真实组三组分母见前表。',
        table(['来源','冻结独立意图 SHA-256'],intent_hashes),
        table(['来源','体型','历史 A_clean_multi 选中',*SCORE_COLUMNS,'历史运行层'],history),
        table(['来源','体型','本轮基线选中 ID 一致','终态姿态哈希一致','七项评分一致'],pair_checks),
        ' · '.join(link(root,path/'run.json',source+' 历史收据') for source,path in REFERENCE.items()),
        '## 收据与逐候选数据',
        ' · '.join(link(root,root/n,n) for n in ('features.csv','physics.csv','intent.csv',
                                                'report/candidate-ledger.csv')),
        table(['来源','体型','线上选择与评分','排名','离线封存','负对照'],[
            [s,h,*(link(root,case.folder/n,n) for n in ('online.json','pool.json','offline.json','negative-control.json'))]
            for (s,h),case in cases.items()]),
    ]


def write_report(root, *, require_complete=True):
    root = root.resolve(strict=True)
    cases = read_cases(root)
    protocol,protocol_hash = verify_final_receipts(root,cases)
    parts = report_parts(root,cases,protocol,protocol_hash)
    destination = root/'report'
    destination.mkdir(exist_ok=True)
    candidate_csv(cases,destination/'candidate-ledger.csv')
    started = perf_counter()
    render_boards(cases,destination)
    parts.extend(['## 同相机三视图复查',
                  '各来源按 01_main、02_aux、03_aux 排列。每行先给输入 RGB，再并列两体型和两臂，包含被选中的失败终态。'
                  f'P6C 使用套件原标定，set_01 使用 P6F 封存有效相机。图板生成 {perf_counter()-started:.3f} s。'
                  ' [渲染输入和哈希](report/render-inputs.json)',
                  '![双体型与双臂选中终态](report/comparison-final.jpg)',
                  '![选中候选清理后起姿](report/comparison-start.jpg)'])
    report = root/'REPORT.md'
    pending = report.with_suffix('.md.tmp')
    pending.write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
    pending.replace(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='P8A run root containing set_01/ and p6c/.')
    parser.add_argument('--require-complete',action='store_true',help='Compatibility option. Final receipts are always required.')
    args = parser.parse_args()
    print(write_report(args.output,require_complete=args.require_complete))


if __name__=='__main__':
    main()
