"""Bind successful GUI runs to inputs, immutable decisions and complete output files.

Completion receipts detect accidental corruption and cross-run substitutions. They are
not signatures against a hostile user able to rewrite the entire local installation.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from azimuth.contracts import ARRAY_FIELDS, DECISION_FIELDS
from azimuth.deployment import PINS
from azimuth.prediction.unified.evidence_contract import input_identity
from azimuth.report import geometry_status
from azimuth.solver.candidate_selection import select
from azimuth.solver.policy import resolve_policy
from azimuth.stages import FIELDS
from .data import ROOT, digest, inspect_case, read, read_triplet

LEGACY_MANIFEST = '442caaa94f99d5418b8692368062fac858b039e2a30d715bbd4f2e4a435564e0'
SHAPES = dict(pose=(55,3), translation=(3,), joints=(55,3), vertices=(10475,3), packed=(69,))
FILES = ('run.json','result.npz','decision.json','metrics.json','summary.json',
         'prediction_summary.json','report.html','visualization/metadata.json')
BASE = ('key','profile','identity','at','seconds','changed')


def require(condition, message):
    if not condition:
        raise ValueError('结果无效 · '+message)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def validate_arrays(p, run):
    specs=run['outputs']['arrays']
    require(set(specs)==set(ARRAY_FIELDS),'数组清单')
    def check(k,a):
        if k=='faces':
            require(a.shape==(20908,3) and a.dtype.kind in 'iu' and a.min()>=0 and a.max()<10475,'面索引')
        else:
            require(a.shape==SHAPES[k.split('_')[-1]] and a.dtype==np.float32 and np.isfinite(a).all(),k)
    with np.load(p/'result.npz',allow_pickle=False) as archive:
        require(sorted(archive.files)==sorted(ARRAY_FIELDS),'结果字段')
        arrays=dict(archive)
        for k,a in arrays.items():
            check(k,a)
            require(specs[k]==dict(shape=list(a.shape),dtype=str(a.dtype),finite=True)
                    and specs[k]['finite'] is True,'数组收据')
        for stage in ('v1_','refined_'):
            require(np.array_equal(arrays[stage+'packed'],np.r_[arrays[stage+'pose'][:22].ravel(),
                     arrays[stage+'translation']]),'原生姿态打包')
    c=run['candidate']
    if c.get('branch_changed'):
        path=p/'pre_selected.npz'
        require(path.is_file() and digest(path)==c['pre_sha256'],'独立首摆摘要')
        with np.load(path,allow_pickle=False) as archive:
            require(sorted(archive.files)==sorted(FIELDS),'独立首摆字段')
            for k in FIELDS:
                check(k,archive[k])
    else:
        require(not (p/'pre_selected.npz').exists() and 'pre_sha256' not in c,'意外首摆')


def _models(u,s,b):
    c=u['candidate']
    profile=c['profile']
    cfg=ROOT/'configs/course_candidates.json'
    require(digest(cfg)==c['registry']==PINS[cfg.name] and profile in ('P3','A','D300'),'模型注册表')
    reg=read(cfg)
    hashes={k:v['sha256'] for k,v in reg['models'].items()}
    if profile=='P3':
        pair=[hashes['regression'],reg['profiles']['B']['sha256']]
        require(c['regression_sha256']==pair,'双候选权重')
        for stage in ('pre','post'):
            scores=c[stage+'_scores']
            for x in scores:
                require(type(x['body']) is bool and type(x['environment']) is bool
                        and type(x['missing']) is int and 0<=x['missing']<=2
                        and type(x['px']) in (int,float) and math.isfinite(x['px']) and x['px']>=0,'候选分数')
            require(len(scores)==2 and list(select(*scores,'P3'))==c[stage],'候选仲裁')
        change=c['pre'][0]!=c['post'][0]
        require(c['branch_changed'] is change and c['cost']['selected_branch']==c['post'][0]
                and c['stages']==dict(pre_selected='pre_selected.npz' if change else 'v1',
                                      post_selected_before='v1',post_selected='refined'),'首摆分支')
        hashes['regression']=pair[int(c['post'][0]=='B')]
    else:
        require(set(c)=={'profile','registry'},'单候选字段')
        if profile=='D300':
            hashes['regression']=reg['profiles'][profile]['sha256']
    for name,key,alias in [('decoder','decoder_candidate',None),('gate','gate_checkpoint','gate_240.pt'),
                           ('regression','regression_checkpoint','regress900.pt'),('local','local_checkpoint','local.pt')]:
        require(u[key]['sha256']==hashes[name],'权重 '+name)
        if alias:
            require(s['model_usage'][alias]['checkpoint_identity']==u[key],'模型调用 '+name)
        if name!='local':
            k=name+'_candidate'
            require(u[key]==s[k]==b[k] and b['receipt'][k+'_sha256']==hashes[name],'模型收据 '+name)
    assets=read(ROOT/'configs/assets_manifest.json')['assets']
    require(set(u['model_assets'])==set(assets)-{'blender.authoring_rig'},'模型资产清单')
    for key,v in u['model_assets'].items():
        require(v['asset_id']==key and all(v[k]==assets[key][k] for k in ('sha256','bytes')),'资产 '+key)


def _check(p,e,views,cad):
    u=read(p/'run.json')
    b=read(p/'decision.json')
    m=read(p/'metrics.json')
    s=read(p/'prediction_summary.json')
    meta=read(p/'visualization/metadata.json')
    summary=read(p/'summary.json')['cases'][u['case']]
    c=u['candidate']
    require(u['status']==s['computation_status']=='success' and re.fullmatch(r'\d{8}T\d{6}Z-[a-f0-9]{8}',u['run_id'])
            and Path(u['output_dir']).name==p.name,'运行标识')
    require(e['profile']==c['profile'] and e['changed'] is c.get('branch_changed',False)
            and all(type(e[k]) in (int,float) and math.isfinite(e[k]) and e[k]>=0 for k in ('at','seconds')),'历史索引')
    require(s['case']==m['case']==u['case']==views.name and
            (e['key']==views.name or e['key']==views.parent.name),'案例名称')
    x=inspect_case(views,cad)
    identity=input_identity(read_triplet(views,cad))
    require(x['identity']==e['identity'] and identity==u['input_identity']==s['input_identity']
            ==b['receipt']['input_identity']==summary['input_identity']
            and s['input_images']==identity['rgb_sha256'],'输入摘要')
    require(b['receipt']['course_manifest_sha256']==u['manifest']['sha256']
            and b['receipt']['asset_manifest_sha256']==digest(ROOT/'configs/assets_manifest.json'),'运行清单')
    _models(u,s,b)
    policy=json.loads(canonical(resolve_policy('obstacle_v5').to_dict()))
    require(canonical(policy)==canonical(u['solver_policy'])==canonical(b['solver_policy']),'求解器策略')
    for file in ('result.npz','decision.json'):
        require(u['outputs'][file]==dict(bytes=(p/file).stat().st_size,sha256=digest(p/file)),file)
    validate_arrays(p,u)
    g=m['current_measured']
    status=geometry_status(g)
    require(status in ('PASS','FAIL') and canonical(summary['geometry_checks'])==canonical(g['geometry_checks'])
            and all(set(g[k]['intersecting_triangles_by_component'])=={box['name'] for box in x['boxes']}
                    for k in ('v1','refined')),'几何记录')
    require(canonical(s['search_trace'])==canonical(b)
            and s['decision']==g['decision']=={k:b[k] for k in DECISION_FIELDS}
            and u['decision_summary']=={k:b[k] for k in DECISION_FIELDS if k!='motion'}
            and summary['chosen']==b['chosen'] and summary['refinement_applied'] is s['refinement_applied']
            and s['applied_route']==b['applied_route'],'搜索决策')
    require(meta==s['visualization'] and meta['camera_order']==[v['camera_id'] for v in meta['cameras']]
            ==identity['camera_ids'],'投影来源')
    files=list(FILES)
    if e['changed']:
        files.append('pre_selected.npz')
    for view,cam in zip(meta['cameras'],x['cameras'],strict=True):
        require((view['width'],view['height'])==(cam['width'],cam['height']),'相机尺寸')
        for key in ('reference','keypoints','v1_skeleton','refined_skeleton','comparison','mesh_v1','mesh_refined'):
            name='compare' if key=='comparison' else key
            file='visualization/'+name+'_'+cam['id']+'.png'
            require(view['files'][key]==file,'可视化绑定')
            files.append(file)
    require(all((p/f).resolve().is_relative_to(p.resolve()) and (p/f).stat().st_size>0 for f in files),'文件范围')
    runtime=u['runtime_config'].copy()
    runtime['runtime_identity']={k:v for k,v in runtime['runtime_identity'].items() if k!='torch_initial_seed'}
    contract=hashlib.sha256(canonical([c['registry'],policy,u['manifest'],runtime])).hexdigest()
    if not (p/'completion.json').is_file() and 'evidence' not in e:
        require(u['manifest']['sha256'] in (LEGACY_MANIFEST,digest(ROOT/'configs/unified_manifest.json')),'未知源码版本')
    record=dict(schema=1,rid=p.name,run_id=u['run_id'],contract=contract,geometry_status=status,
                index={k:e[k] for k in BASE},files={f:digest(p/f) for f in files})
    return record


def _entry(record,sha):
    return dict(**record['index'],geometry_status=record['geometry_status'],contract=record['contract'],
                run_id=record['run_id'],evidence='sealed' if sha else 'legacy',completion_sha256=sha)


def seal(p,entry,views,cad):
    """Only call on a newly produced successful run, before publishing its index."""
    require(read(p/'run.json')['manifest']['sha256']==digest(ROOT/'configs/unified_manifest.json'),'仅登记当前版本')
    record=_check(p,entry,views,cad)
    path=p/'completion.json'
    with path.open('xb') as out:
        out.write(canonical(record))
    return _entry(record,digest(path))


def verify(p,entry,views,cad):
    """Validate on every consume. Legacy evidence has no new signature or export authority."""
    try:
        record=_check(p,entry,views,cad)
        path=p/'completion.json'
        sha=None
        if path.exists():
            sha=digest(path)
            require(path.read_bytes()==canonical(record),'完成记录')
        else:
            require(read(p/'run.json')['manifest']['sha256']==LEGACY_MANIFEST,'缺少完成凭据')
            require(entry.get('evidence','legacy')=='legacy' and not entry.get('completion_sha256'),'缺少完成记录')
        trusted=_entry(record,sha)
        require((not sha and set(entry)==set(BASE)) or canonical(trusted)==canonical(entry),'历史身份')
        return trusted
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('结果不完整或身份不符，已隔离') from exc
