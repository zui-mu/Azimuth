"""Opt-in table reachability experiment with an independently scored candidate pool."""
import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from . import p6b_runtime as runtime
from . import p6b_slice as slice_
from .body import load_shape_pose, save_shape_pose
from .boundary_funnel import BoundaryDecision, decode
from .camera_registration import project
from .dual_track_evaluator import evaluate
from .p4_stage2_pilot import AUDIT, _json, _load_scorer, _pose_sha, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p5c_batch_yield import CASE_SECONDS, ITERATIONS
from .p6b_kit import load_kit, table_inputs
from .p6c_seeding import image_arm_directions
from .p6d_observations import endpoint_shadow, image_evidence
from .p7b_shadow_audit import _measure_fold

BASE = '9192128f78a604578120fd9b7949421e1512aaa5'
PROCEDURAL = AUDIT/'p6b-table-brace-slice-20261201T092047Z'/'development-locked'
P6C = AUDIT/'p6c-table-brace-closure-20261201T150227Z'
P6F = AUDIT/'p6f-real-ai-backend-20261202T011454Z-run'
HISTORICAL_INVENTORY = AUDIT/'p8-readiness-audit-20261202T014428Z'/'inventory.json'
SOURCES = ('set_01','p6c')
ARMS = ('baseline','new')
POOL_SIZE = 24
TOP_K = 4


def _atomic(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    _write(tmp, data)
    tmp.replace(path)


def _code_hash():
    files = ('p8a_pool.py','p8a_reach.py','p6b_runtime.py','p6c_seeding.py','hand_seed.py',
             'p4_joint_search.py','acceptance.py','dual_track_evaluator.py','p6d_observations.py',
             'p5b_route_a.py','p6b_image_gate.py','p6b_slice.py','boundary_funnel.py')
    return {name:_sha(Path(__file__).with_name(name)) for name in files}


def _inputs(source, cad, assets):
    """Open RGB and calibration only. Independent readings are opened in _score_case."""
    from unified_v1._core.dwpose import DETECTOR_NAME, POSE_NAME
    from unified_v1.runtime import ASSETS

    real = source=='set_01'
    archive = P6F/'set_01/slice' if real else P6C
    lock = _read(archive/'input-lock.json')
    kit = Path(lock['kit'])
    manifest = load_kit(kit,cad,assets)
    rgb = slice_._rgb_files(kit if real else PROCEDURAL)
    if lock['assets']!=assets or lock['kit_sha256']!=_sha(kit/'kit.lock.json'):
        raise ValueError('Baseline CAD, body or calibration differs.')
    images = {str(p):_sha(p) for p in rgb}
    if images!=lock['images'] or lock['detector_sha256']!={
            n:_sha(ASSETS/n) for n in (DETECTOR_NAME,POSE_NAME)}:
        raise ValueError('Baseline RGB or detector differs.')
    registered = None
    seal = None
    if real:
        seal = _read(P6F/'completion.json')
        if seal['head']!=BASE:
            raise ValueError('Incorrect registered baseline version.')
        base = archive/'neutral/A_single'
        runtime_file = base/'runtime.json'
        for path in (runtime_file, *(base/name for name in runtime.REGISTRATION_FILES)):
            if _sha(path)!=seal['paired_input_sha256'][str(path.relative_to(P6F))]:
                raise ValueError(f'Registered runtime evidence changed: {path}')
        registered = runtime.RegisteredViews.from_arm(base,_read(runtime_file))
    return dict(rgb=rgb, kit=kit, manifest=manifest, registered=registered, archive=archive,
                real=real, lock=lock, seal=seal,
                source_block=sha256(''.join(images.values()).encode()).hexdigest())


def _seal_protocol(out):
    from .p8a_reach import protocol

    code = _code_hash()
    contract = dict(
        base=BASE, scope=dict(cad='table_variant',source_count=2,shapes=list(runtime.SHAPES),cases=4),
        source_order=list(SOURCES), shape_order=list(runtime.SHAPES), arm_order=list(ARMS),
        code_sha256=code, pool_size=POOL_SIZE, top_k=TOP_K, geometry=protocol(),
        seed=1103, frontend='Route A DWPose',
        backend=dict(p5f_switches=vars(runtime.OFF),iterations=ITERATIONS,search_soft_seconds=CASE_SECONDS),
        ranking='ascending rank_key then design index; identical pose hashes retain first ranked row',
        final_selection='frozen A_clean_multi physical validity, certificate, contacts, collisions, image limb tie-break and trial order',
        timing=dict(online_seconds=runtime.GROUP_SECONDS,
                    online='cold arm; charge original shared registration minus actual replay cost when positive',
                    offline='full per-candidate search budget plus admission, audit and scoring; per-case wall times',
                    reuse='same protocol, seed pose, locked runtime context and full search allowance; no timeout; verified terminal hash'),
        failures=['geometrically_excluded','funnel_reject','not_run','timed_out',
                  'completed_physical_failure','completed_physical_pass'],
        independent_scoring='after writing selected hashes, rank receipts and candidate physical outputs',
    )
    path = out/'protocol.json'
    if path.exists():
        if _read(path)!=contract:
            raise ValueError('Preregistered protocol or code changed. Use a new audit directory.')
    else:
        _atomic(path, contract)
        (out/'protocol.sha256').write_text(_sha(path)+'\n',encoding='ascii')
    if (out/'protocol.sha256').read_text().strip()!=_sha(path):
        raise ValueError('Protocol hash mismatch.')
    return _sha(path)


def _candidate_order(candidates):
    ordered = sorted(range(len(candidates)),key=lambda i:(tuple(candidates[i][2]['rank_key']),i))
    by_index = {}
    first = {}
    eligible = []
    for rank,index in enumerate(ordered,1):
        q,t,features = candidates[index]
        name = f'coupled_palm_foot_p8a_{index+1:02d}'
        pose_id = _pose_sha(q,t)
        duplicate = first.get(pose_id)
        excluded = bool(features.get('geometry_proven_excluded',False))
        if duplicate is None and not excluded:
            first[pose_id] = name
            eligible.append(name)
        by_index[index] = dict(candidate_id=name,rank=rank,pose_sha256=pose_id,
                               duplicate_of=duplicate,excluded=excluded,features=features)
    return [by_index[i] for i in range(len(candidates))],eligible[:TOP_K]


@contextmanager
def _locked_runtime_intent(mode):
    original = Path.open
    blocked = {'intent.json','pose-audit.json','b-calibration-shadow.json','scored.json'}

    def read_guard(path, *args, **kwargs):
        if path.name in blocked or path.name.endswith('-final.npz'):
            if mode=='substituted' and path.name=='intent.json':
                from io import StringIO
                return StringIO('{"decoy":true}')
            raise FileNotFoundError(f'Runtime evidence excludes {path.name}')
        return original(path,*args,**kwargs)

    with patch.object(Path,'open',read_guard):
        yield


def _pool_callback(case, protocol_hash):
    from .p8a_reach import propose

    def build(body,cad,q,t,graph,points,cameras,raw,primary,gates):
        evidence = image_evidence(cameras,raw,gates,cad,routed={str(i):p for i,p in points.items()})
        for wrist, index in (('left_wrist',9),('right_wrist',10)):
            evidence[wrist]['routed_support'] = points[index]['support']
            evidence[wrist]['raw_detected_views'] = [
                name for name,row in raw.items() if row is not None and np.isfinite(row[0][index]).all()
                and row[1][index]>0.]
        with _locked_runtime_intent('missing'):
            candidates = list(propose(body,cad,q,t,graph,points,cameras,primary,evidence))
        if len(candidates)!=POOL_SIZE:
            raise ValueError('Unregistered pool size.')
        rows,top4 = _candidate_order(candidates)
        poses_path = case/'pool-poses.npz'
        np.savez(poses_path,q=[item[0] for item in candidates],t=[item[1] for item in candidates],
                 betas=body.betas.numpy(),raw_q=q,raw_t=t)
        _atomic(case/'context.json',dict(cameras=cameras,graph=graph,points=points,observations=primary,
                                         detector=raw,image_consistency=evidence,gate_views=gates))
        by_id = {row['candidate_id']:item[:2] for row,item in zip(rows,candidates,strict=True)}
        _atomic(case/'pool.json',dict(rows=rows,top4=top4,protocol_sha256=protocol_hash,
                                     top4_pose_sha256={name:_pose_sha(*by_id[name]) for name in top4},
                                     poses_sha256=_sha(poses_path),
                                     context_sha256=_sha(case/'context.json'),
                                     unique_pose_count=len({row['pose_sha256'] for row in rows})))
        return {name:by_id[name] for name in top4}

    return build


def _slim_score(score):
    return {k:v for k,v in score.items() if k!='evidence'}


def _state(runtime_row, finished, excluded=False):
    if excluded:
        return 'geometrically_excluded'
    if runtime_row.get('failure')=='boundary_funnel':
        return 'funnel_reject'
    if not finished:
        return 'not_run'
    if runtime_row.get('timed_out'):
        return 'timed_out'
    return ('completed_physical_pass' if runtime_row['track_a'] or runtime_row['track_b']
            else 'completed_physical_failure')


def _physical(verification, certificate):
    return dict(strict=certificate['status'],physical_a=verification['track_a']['physical'],
                physical_b=verification['track_b']['physical'],
                contacts=certificate['contacts'],support=certificate['support'],
                cad=certificate['cad'],self_intersection=certificate['self_intersection'],
                checks=certificate['checks'],ground_min_mm=certificate['ground_min_mm'])


def _wrist_pixels(joints, context):
    residuals = {}
    for camera in context['cameras']:
        view = camera['id']
        raw = context['detector'][view]
        predicted, depths = project(joints[[20,21]],camera)
        residuals[view] = {
            side:(float(np.linalg.norm(uv-np.asarray(raw[0][key]))) if
                  raw is not None and depth>0. and raw[1][key]>0. else None)
            for uv,depth,key,side in zip(predicted,depths,(9,10),('left','right'),strict=True)}
    return residuals


def _write_trial(case, folder, name, seed, evidence, runtime_row, outcome, capture, origin,
                 scout, cad, source, protocol_hash, scorer, budget_seconds):
    record = dict(candidate_id=name,runtime=runtime_row,initial_pose_sha256=_pose_sha(*seed),
                  order_context_sha256=_sha(case/'context.json') if origin!='baseline' else None,
                  protocol_sha256=protocol_hash, origin=origin, charged_seconds=budget_seconds,
                  state=_state(runtime_row,outcome is not None))
    if outcome:
        body, verifier = scout
        files = {kind:folder/f'{name}-{kind}.npz' for kind in ('start','final')}
        if origin=='baseline':
            files['before_cleanup'] = folder/f'{name}-before-cleanup.npz'
            save_shape_pose(files['before_cleanup'],*seed,body.betas.numpy())
        q,t,_ = load_shape_pose(files['start'])
        contacts = outcome['decision'].contacts
        initial = capture['initial_certificate']
        context = _read(case/'context.json')
        from .p5c_batch_yield import _readings

        kwargs = dict(scorer=scorer,readings=_readings(scorer,runtime.INTENT,contacts),
                      decision=outcome['decision'],spec=runtime.SPEC,anchor=seed)
        start_score = evaluate(verifier,q,t,cad,contacts,certificate=initial,**kwargs)
        record.update(search_allowance_s=capture['search_allowance_s'],
                      final_sha256=_pose_sha(*outcome['pose']),post_cleanup_sha256=_pose_sha(q,t),
                      pose_files={k:str(v.relative_to(case)) for k,v in files.items()},
                      pose_file_sha256={k:_sha(v) for k,v in files.items()},
                      decision=runtime_row['boundary'])
        # Commit physical selection evidence before reading P7B geometry.
        shadow_seal = evidence.with_name(evidence.stem+'-endpoint-seal.json')
        _atomic(shadow_seal,record)
        stages = [('raw',seed,capture['raw_certificate'],None),('initial',(q,t),initial,start_score),
                  ('final',outcome['pose'],outcome['proof'],outcome['evaluation'])]
        telemetry = {}
        for label,pose,cert,physical in stages:
            vertices,joints = decode(body,*pose)
            fold = _measure_fold(verifier,vertices,cert['self_intersection'],
                                 source['model']['model_sha256'],variant='p8a_post_attempt')
            from .p5c_proposals import macro_check

            telemetry[label] = dict(
                max_depth_mm=fold['max_local_depth_mm'],region_counts=fold['anatomical_counts'],
                physical=_physical(physical,cert) if physical is not None else runtime._metrics(cert),
                forward_lean_deg=macro_check(runtime.ACTION,joints)[1]['forward_lean_deg'],
                directions=scorer.direction_features(joints),
                wrist_reprojection_px=_wrist_pixels(joints,context))
        record.update(telemetry=telemetry, endpoint_seal_sha256=_sha(shadow_seal))
    _atomic(evidence,record)
    return record


def _load_runtime_context(case, protocol_hash):
    pool = _read(case/'pool.json')
    if (pool['protocol_sha256']!=protocol_hash or pool['poses_sha256']!=_sha(case/'pool-poses.npz')
            or pool['context_sha256']!=_sha(case/'context.json')):
        raise ValueError('The sealed pool or its runtime context changed.')
    context = _read(case/'context.json')
    context['points'] = {int(k):v for k,v in context['points'].items()}
    context['observations'] = {k:tuple(np.asarray(x) for x in v) if v is not None else None
                               for k,v in context['observations'].items()}
    with np.load(case/'pool-poses.npz',allow_pickle=False) as archive:
        candidates = {row['candidate_id']:(q,t) for row,q,t in zip(pool['rows'],archive['q'],archive['t'],strict=True)}
    if any(_pose_sha(*candidates[r['candidate_id']])!=r['pose_sha256'] for r in pool['rows']):
        raise ValueError('Pose-array hash differs from candidate receipt.')
    return pool,context,candidates


def _reusable(record, case, pose_hash, protocol_hash):
    if (record.get('protocol_sha256')!=protocol_hash or record.get('origin')!='online'
            or record.get('order_context_sha256')!=_sha(case/'context.json')
            or record.get('initial_pose_sha256')!=pose_hash):
        return False
    if record['state']=='funnel_reject':
        return True
    return (record['state'] in ('completed_physical_failure','completed_physical_pass')
            and record['search_allowance_s']==CASE_SECONDS
            and all(_sha(case/name)==record['pose_file_sha256'][k] for k,name in record['pose_files'].items()))


def _online(case, source, shape, model, cad, assets, protocol_hash, inputs):
    receipt = case/'online-sealed.json'
    if (case/'online-complete.json').exists():
        existing = _read(receipt)
        if (existing['protocol_sha256']!=protocol_hash
                or _read(case/'online-complete.json')['sha256']!=_sha(receipt)):
            raise ValueError('Cannot resume with a different protocol.')
        return

    case.mkdir(parents=True,exist_ok=True)
    bodies = {}
    arms = {}
    arm_cost = {}
    for arm in ARMS:
        folder = case/arm
        if folder.exists():
            raise ValueError(f'An interrupted online arm exists. Preserve it and move it before replay: {folder}')
        cv2.setRNGSeed(1103)
        captures = {}
        row, selected = runtime.search_arm(
            model,cad,inputs['kit'],inputs['manifest'],inputs['rgb'],shape,'A_clean_multi',folder,
            capture_raw=True,camera_reregister=inputs['real'],registered=inputs['registered'],
            candidate_pool=_pool_callback(case,protocol_hash) if arm=='new' else None,
            trial_captures=captures)
        seconds = row['cost']['runtime_wall_s']+row.get('shared_registration_reserved_s',0.)
        arm_cost[arm] = seconds
        arms[arm] = row
        print(source,shape,arm,row.get('selected'),round(seconds,2),flush=True)
        if selected:
            expected = folder/f"{row['selected']}-final.npz"
            q,t,_ = load_shape_pose(expected)
            if _pose_sha(q,t)!=row['selected_sha256']:
                raise ValueError('Selected pose changed before sealing.')
        bodies[arm] = captures
    _atomic(receipt,dict(arms=arms,charged_seconds=arm_cost,
                         selected_sha256={k:arms[k].get('selected_sha256') for k in ARMS},
                         protocol_sha256=protocol_hash))

    scorer,_ = _load_scorer()
    body,_,verifier = runtime._body_runtime(model,shape)
    _,_,candidates = _load_runtime_context(case,protocol_hash)
    (case/'online-candidates').mkdir(exist_ok=True)
    for arm in ARMS:
        for name,(row,outcome,capture) in bodies[arm].items():
            if arm=='baseline' and (not outcome or name!=arms[arm].get('selected')):
                continue
            seed = outcome['anchor'] if outcome else candidates[name]
            target = case/'online-candidates'/f'{name}.json'
            _write_trial(case,case/arm,name,seed,target,row,outcome,capture,
                         'online' if arm=='new' else 'baseline',
                         (body,verifier),cad,assets,protocol_hash,scorer,arm_cost[arm])
    _atomic(case/'online-complete.json',dict(sha256=_sha(receipt),protocol_sha256=protocol_hash))


def _offline(case, source, shape, model,cad,assets,protocol_hash):
    started = perf_counter()
    pool,ctx,seeds = _load_runtime_context(case,protocol_hash)
    scorer,_ = _load_scorer()
    body,_,verifier = runtime._body_runtime(model,shape)
    directions = image_arm_directions(ctx['points'])
    _negative_control(case,body,cad,ctx,pool)
    rows = []
    for item in pool['rows']:
        name = item['candidate_id']
        folder = case/'candidates'/name
        folder.mkdir(parents=True,exist_ok=True)
        receipt = folder/'trial.json'
        if receipt.exists():
            record = _read(receipt)
            if record['protocol_sha256']!=protocol_hash or record['initial_pose_sha256']!=item['pose_sha256']:
                raise ValueError(f'Existing offline attempt changed protocol: {name}')
        else:
            mark = perf_counter()
            prior = case/'online-candidates'/f'{name}.json'
            previous = _read(prior) if prior.is_file() else None
            if item['excluded']:
                record = dict(candidate_id=name,origin='offline',state='geometrically_excluded',
                              initial_pose_sha256=item['pose_sha256'],protocol_sha256=protocol_hash,runtime={})
                _atomic(receipt,record)
            elif previous and _reusable(previous,case,item['pose_sha256'],protocol_hash):
                record = dict(previous, origin='reused_online')
                _atomic(receipt,record)
            else:
                capture = {}
                runtime_row,outcome = runtime._runtime_trial(
                    name,seeds[name],body,cad,verifier,ctx['graph'],ctx['cameras'],ctx['observations'],
                    scorer,folder,float('inf'),directions,capture=capture)
                record = _write_trial(case,folder,name,seeds[name],receipt,runtime_row,outcome,capture,'offline',
                                      (body,verifier),cad,assets,protocol_hash,scorer,perf_counter()-mark)
            print(source,shape,name,record['state'],record['origin'],flush=True)
        rows.append(dict(candidate_id=name,sha256=_sha(receipt),state=record['state'],origin=record['origin'],
                         seconds=record.get('charged_seconds') if record['origin']=='offline' else 0.))
    _atomic(case/'offline.json',dict(rows=rows,elapsed_s=perf_counter()-started,
                                      protocol_sha256=protocol_hash))


def _negative_control(case,body,cad,context,pool):
    from .p8a_reach import propose

    target = case/'negative-control.json'
    if target.exists():
        return
    with np.load(case/'pool-poses.npz',allow_pickle=False) as arrays:
        q,t = arrays['raw_q'],arrays['raw_t']
    trials = []
    for decoy in ('missing','substituted'):
        with _locked_runtime_intent(decoy):
            again = list(propose(body,cad,q,t,context['graph'],context['points'],context['cameras'],
                                 context['observations'],context['image_consistency']))
            rows,top4 = _candidate_order(again)
            # Canonical serialization tests every field, not just the winning ID.
            if json.loads(_json(rows))!=pool['rows'] or top4!=pool['top4']:
                raise ValueError(f'The {decoy} negative control changed candidate poses, features, or sort.')
            trials.append(dict(mode=decoy,rows_equal=True,top4=top4,count=len(rows)))
    _atomic(target,dict(passed=True,pool_sha256=_sha(case/'pool.json'),trials=trials))


def _score_record(case, trial, shape, model,cad,scorer,readings):
    if 'final_sha256' not in trial:
        return dict(a_joint=False,b_joint=False,independent_intent='no_candidate',seconds=0.)
    for label,name in trial['pose_files'].items():
        if _sha(case/name)!=trial['pose_file_sha256'][label]:
            raise ValueError('Endpoint file changed after selection.')
    q,t,_ = load_shape_pose(case/trial['pose_files']['final'])
    if _pose_sha(q,t)!=trial['final_sha256']:
        raise ValueError('Endpoint pose changed after selection.')
    anchor_q,anchor_t,_ = load_shape_pose(case/trial['pose_files'].get('before_cleanup',trial['pose_files']['start']))
    if trial['origin']!='baseline':
        with np.load(case/'pool-poses.npz',allow_pickle=False) as arrays:
            index=int(trial['candidate_id'].split('_')[-1])-1
            anchor_q,anchor_t=arrays['q'][index],arrays['t'][index]
    decision = BoundaryDecision(**trial['decision'])
    _,_,verifier = runtime._body_runtime(model,shape)
    # Independent proof replay is outside the runtime timing and never reranks.
    proof = verifier.evaluate(q,t,cad,decision.contacts)
    selected = dict(pose=(q,t),decision=decision,proof=proof,anchor=(anchor_q,anchor_t),evaluation=None)
    row = dict(shape=shape,first_failed_layer=trial['runtime']['failure'])
    return slice_._score(model,cad,selected,row,readings,scorer)


def _score_case(case,source,shape,model,cad,assets,inputs):
    online = _read(case/'online-sealed.json')
    offline = _read(case/'offline.json')
    scorer,_ = _load_scorer()
    intent = inputs['kit']/'intent.json' if source=='set_01' else PROCEDURAL/'score-only/intent.json'
    readings,intent_hash = slice_._read_intent(intent,scorer)
    if source=='set_01':
        expected = _read(P6F/'input-registration.json')['slots']['set_01']['sealed_intent_sha256']
    else:
        expected = _read(P6C/'run.json')['independent_intent_sha256']
    if intent_hash!=expected:
        raise ValueError('Independent intent has changed.')
    comparison = {}
    on_candidates = {}
    for arm in ARMS:
        name = online['arms'][arm].get('selected')
        if name:
            trial = _read(case/'online-candidates'/f'{name}.json')
            if trial['final_sha256']!=online['selected_sha256'][arm]:
                raise ValueError('Online selection hash does not match trial.')
            comparison[arm] = _score_record(case,trial,shape,model,cad,scorer,readings)
            _atomic(case/f'{arm}-shadow.json',endpoint_shadow(
                model,assets['model']['model_sha256'],cad,case/arm,online['arms'][arm]))
        else:
            comparison[arm] = dict(a_joint=False,b_joint=False,independent_intent='no_candidate')
    for p in sorted((case/'online-candidates').glob('coupled_palm_foot_p8a_*.json')):
        trial = _read(p)
        key = trial['candidate_id']
        on_candidates[key] = (comparison['new'] if key==online['arms']['new'].get('selected')
                              else _score_record(case,trial,shape,model,cad,scorer,readings))
    for item in offline['rows']:
        folder = case/'candidates'/item['candidate_id']
        if _sha(folder/'trial.json')!=item['sha256']:
            raise ValueError('An offline trial changed before scoring.')
        trial = _read(folder/'trial.json')
        score = (on_candidates[trial['candidate_id']] if trial['origin']=='reused_online'
                 else _score_record(case,trial,shape,model,cad,scorer,readings))
        _atomic(folder/'intent.json',dict(candidate_id=trial['candidate_id'],intent_sha256=intent_hash,score=score))
    historical = next(r for r in _read(inputs['archive']/'run.json')['rows']
                      if r['shape']==shape and r['arm']=='A_clean_multi')
    keys = ('strict','a_physical','b_physical','a_intent','b_intent','a_joint','b_joint')
    replay = dict(selected_matches=historical.get('selected')==online['arms']['baseline'].get('selected'),
                  sha_matches=historical.get('selected_sha256')==online['selected_sha256']['baseline'],
                  scores_match=all(historical['score'].get(k)==comparison['baseline'].get(k) for k in keys),
                  original_selected_sha256=historical.get('selected_sha256'))
    _atomic(case/'online.json',dict(**online,comparison=comparison,
                 top4_scores={k:_slim_score(v) for k,v in on_candidates.items()},
                 same_condition_baseline=replay,independent_intent_sha256=intent_hash))


def _csv(path,rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as output:
        writer = csv.DictWriter(output, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v
                             for k,v in row.items()})


def _export(root):
    f,p,s = [],[],[]
    for source in SOURCES:
        for shape in runtime.SHAPES:
            case = root/source/shape
            meta = _read(case/'meta.json')
            for item in _read(case/'pool.json')['rows']:
                name = item['candidate_id']
                folder = case/'candidates'/name
                if not (folder/'intent.json').is_file():
                    raise ValueError(f'Incomplete case: {case}')
                id_fields = dict(case=source,shape=shape,candidate_id=f'{source}/{shape}/{name}',
                                 source_block=meta['source_block'])
                f.append(dict(**id_fields,rank=item['rank'],seed_sha256=item['pose_sha256'],
                              rgb_sha256=meta['rgb_sha256'],cad_sha256=meta['cad_sha256'],
                              features=item['features']))
                trial = _read(folder/'trial.json')
                row = dict(**id_fields,state=trial['state'],origin=trial['origin'],
                           start_sha256=trial.get('post_cleanup_sha256'),final_sha256=trial.get('final_sha256'),
                           search_s=trial['runtime'].get('search_s'),
                           timed_out=trial['runtime'].get('timed_out'))
                for stage,value in trial.get('telemetry',{}).items():
                    if stage=='raw':
                        continue
                    physical=value['physical']
                    for key in ('strict','physical_a','physical_b'):
                        row[f'{stage}_{key}']=physical[key]
                    row[f'{stage}_cad_pairs'] = physical['cad']['surface_pair_count']
                    row[f'{stage}_self_pairs'] = physical['self_intersection']['new_pair_count']
                p.append(row)
                saved = _read(folder/'intent.json')
                s.append(dict(**id_fields,intent_sha256=saved['intent_sha256'],**_slim_score(saved['score'])))
    for name,rows in (('features',f),('physics',p),('intent',s)):
        _csv(root/(name+'.csv'),rows)
    inventory = _read(HISTORICAL_INVENTORY)
    groups = [r['key'] for r in inventory['groups']]
    blocks = sorted({(g[0],g[2],g[3]) for g in groups})
    if len(groups)!=43 or len(blocks)!=15:
        raise ValueError('Historical inventory provenance does not reproduce.')
    _atomic(root/'source-blocks.json',dict(
        historical_inventory_sha256=_sha(HISTORICAL_INVENTORY),
        historical_groups=groups,historical_cross_shape_blocks=blocks,
        p8a_cross_shape_blocks=sorted({('table_variant','brace_double',r['source_block']) for r in f}),
        split_unit='CAD, action family and origin; keep all shape variants and retries together'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('initialize','online','offline','score','export'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',choices=SOURCES)
    parser.add_argument('--shape',choices=runtime.SHAPES)
    args = parser.parse_args(argv)
    out = slice_._new_path(args.output,'p8a-joint-reachability-',existing=True)
    configure_threads()
    cv2.setNumThreads(1)
    if args.phase=='initialize':
        _seal_protocol(out)
        return
    if not (out/'protocol.json').is_file():
        raise ValueError('Execute initialize before an experiment.')
    protocol_hash = _seal_protocol(out)
    if args.phase=='export':
        _export(out)
        return
    model,cad,assets = table_inputs()
    sources = (args.source,) if args.source else SOURCES
    shapes = (args.shape,) if args.shape else runtime.SHAPES
    for source in sources:
        inputs = _inputs(source,cad,assets)
        for shape in shapes:
            case = out/source/shape
            case.mkdir(parents=True,exist_ok=True)
            meta = dict(source_block=inputs['source_block'],rgb_sha256=inputs['lock']['images'],
                        cad_sha256=cad.sha256,shape=shape,source=source)
            if (case/'meta.json').is_file() and _read(case/'meta.json')!=meta:
                raise ValueError('Case provenance changed.')
            _atomic(case/'meta.json',meta)
            if args.phase=='online':
                _online(case,source,shape,model,cad,assets,protocol_hash,inputs)
            elif args.phase=='offline':
                _offline(case,source,shape,model,cad,assets,protocol_hash)
            else:
                _score_case(case,source,shape,model,cad,assets,inputs)


if __name__=='__main__':
    main()
