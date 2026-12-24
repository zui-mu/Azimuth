"""Paired development analysis. All computations are on sealed outputs."""
from collections import defaultdict, Counter
import numpy as np
from .scoring import table, D, read, emit, SIDES
from .runner import ARMS, P, sha


def groups(rows,field):
    g=defaultdict(list)
    for r in rows:
        g[r[field]].append(r)
    return g


def stats(x):
    return dict(mean=float(np.mean(x)),median=float(np.median(x)),max=float(max(x)),
                p95=float(np.percentile(x,95)),min=float(min(x)))


def summary(rows):
    fields='strict hands action feet_correct support_ok collision_free body_clear forearm_torso armrest_intersections seat_pattern_match seat_min_ok seat_bilateral seat_unknown changed active_correct inactive_correct left_correct right_correct active_hand_ok'.split()
    ans={k:sum(int(r[k]) for r in rows) for k in fields}
    for k in ('mpjpe22 mpjpe55 pelvis left_wrist right_wrist left_wrist_deg right_wrist_deg arm_deg '
              'active_brier active_nll inactive_brier inactive_nll ground_mm cad_mm robust_px '
              'seat_gap_mae_mm seat_gap_max_error_mm first_s solver_s').split():
        values=[r[k] for r in rows if r[k] is not None]
        if values:
            ans[k]=float(np.mean(values))
    thigh=[r for r in rows if r['group']=='thigh']
    return dict(n=len(rows),**ans,thigh_n=len(thigh),thigh_semantic=sum(x['semantic'] for x in thigh),
                thigh_double=sum(x['double_patch'] for x in thigh),decoder_records=sum(bool(r['calls']) for r in rows),
                decoder_calls=sum(r['calls'] for r in rows),route_changes=sum(r['route']!=r['applied'] for r in rows))


def pairing(x,y):
    return dict(gained=sum(b['strict'] and not a['strict'] for a,b in zip(x,y)),
        lost=sum(a['strict'] and not b['strict'] for a,b in zip(x,y)),
        retained=sum(a['strict'] and b['strict'] for a,b in zip(x,y)),
        failed=sum(not a['strict'] and not b['strict'] for a,b in zip(x,y)))


def traces():
    logs={}
    run={}
    candidates=[]
    for a in range(10):
        key=f'A{a}'
        records=[read(D/key/f'{i:03}.json') for i in range(48)]
        logs[key]=records
        run[key]={k:stats([r['times'].get(k,0) for r in records]) for k in
                  set().union(*(r['times'] for r in records))}
        run[key]['totals']=stats([r['times']['first']+r['times']['solver'] for r in records])
        run[key]['wall_sum']=sum(r['times']['first']+r['times']['solver'] for r in records)
        run[key]['counts']=dict(sum((Counter(r['counts']) for r in records),Counter()))
        for i,r in enumerate(records):
            s=r['solver']
            lo=s['lower']
            hands=s.get('hand_candidate_counts') or {}
            counts={k:sum((h.get(k) or 0) for h in hands.values()) for k in
                    ('ik_trials_total retained_unique_candidates_total generated_geometry_candidates_total '
                     'local_refinement_candidates exact_checked duplicate_exact_attempts obstacle_aware_candidates_generated '
                     'obstacle_aware_checked obstacle_aware_accepted').split()}
            rejects=[p.get('rejected') for p in s['proposals'] if p.get('rejected')]
            candidates.append(dict(arm=key,index=i,chosen=s['chosen'],lower=lo['mode'],
                lower_returned=lo.get('lower_candidates_generated',0),lower_reason=lo.get('dual_plantar_failure',{}).get('reason'),
                lower_rejected=len(lo.get('dual_plantar_failure',{}).get('rejected_combinations',[])),
                unavailable='v1_arm_resolve' if a==6 else '',pending='pending_contact_repair' in rejects,
                proposals=rejects,fallback=s.get('fallback_reason'),reject=s.get('rejection_counts'),
                detail=[h.get('obstacle_aware_detail') for h in hands.values()],**counts))
    table('candidate_statistics',candidates)
    run['cache']=dict(raw_reads=480,intervention_reuse=0,A10_reuse_A0_pre=48,
                      identity='protocol.ids and cache; exact score reuse only same index and mesh/joints bytes')
    emit(D/'runtime_summary.json',run)
    return logs


def compare_local(logs):
    out=[]
    for x,y in [('A2','A1'),('A1','A0'),('A2','A0')]:
        for i,(a,b) in enumerate(zip(logs[x],logs[y])):
            for k,mask in [('foot_m','foot_valid'),('hand_m','hand_valid'),('palm_normal','palm_normal_valid'),('pelvis_z_m','pelvis_valid')]:
                a0,b0=a['local'],b['local']
                assert a0[mask]==b0[mask]
                valid=np.asarray(a0[mask]).reshape(-1)
                dim=1 if k=='pelvis_z_m' else 3
                def unpack(data):
                    return np.asarray([data[k]] if dim==1 else data[k],dtype=object)
                for n,ok in enumerate(valid):
                    if not ok:
                        continue
                    def part(t):
                        raw=unpack(t)
                        if dim==1:
                            return np.asarray(raw,float).reshape(-1)
                        if raw.ndim==1 and isinstance(raw[0],list):
                            return np.array(raw[n],float)
                        return np.asarray(raw.reshape(-1,dim)[n],float)
                    l,r=part(a0),part(b0)
                    value=np.degrees(np.arccos(np.clip(l@r,-1,1))) if k=='palm_normal' else np.linalg.norm(l-r)*1000
                    out.append(dict(source=x,target=y,index=i,quantity=k,slot=n,change_mm_or_deg=value))
    table('local_changes',out)


def main():
    rows=read(D/'results.json')
    assert len(rows)==1056
    by=groups(rows,'arm')
    fixed={r['index'] for r in by['A0'] if r['primary']}
    logs=traces()
    compare_local(logs)
    tables=defaultdict(list)
    for arm,rs in by.items():
        stages=groups(rs,'stage')
        pre,post=stages['pre'],stages['post']
        assert len(pre)==len(post)==48
        tables['solver_contribution'].append(dict(arm=arm,**pairing(pre,post),
            hand_keep=sum(a['hands'] and b['hands'] for a,b in zip(pre,post)),
            hand_loss=sum(a['hands'] and not b['hands'] for a,b in zip(pre,post)),
            changed=sum(r['changed'] for r in post),seconds=sum(r['solver_s'] for r in post)))
        for stage,items in stages.items():
            base=groups(by['A0'],'stage')[stage]
            meta=dict(arm=arm,stage=stage)
            summary_row=summary(items)
            tables['ablation_matrix'].append(dict(**meta,**summary_row,poses=len(groups(items,'pose_sha256')),
                families=len(groups(items,'family')),furniture=len(groups(items,'furniture')),missing=0,nonfinite=0))
            tables['model_contribution'].append(dict(**meta,**pairing(items,base),
                **{k:summary(base)[k]-summary_row[k] for k in ('strict','feet_correct','hands','collision_free','mpjpe22','solver_s')}))
            for field in ('family','furniture','appearance','group','lift','active'):
                for name,g in groups(items,field).items():
                    tables['family_results'].append(dict(**meta,split=field,group=name,**summary(g)))
            tables['decoder_subset'].append(dict(**meta,**summary([x for x in items if x['index'] in fixed])))
            posegroups=groups(items,'pose_sha256')
            assert len(posegroups)==36
            for name,g in posegroups.items():
                tables['unique_pose_results'].append(dict(**meta,pose=name,indices=[r['index'] for r in g],
                    strict_fraction=np.mean([r['strict'] for r in g]),all_pass=all(r['strict'] for r in g),**summary(g)))
                if len(g)==2:
                    x,y=sorted(g,key=lambda r:r['appearance'])
                    assert (x['appearance'],y['appearance'])==('plain','varied')
                    tables['appearance_sensitivity'].append(dict(**meta,plain=x['index'],varied=y['index'],
                        strict_plain=x['strict'],strict_varied=y['strict'],pattern_plain=x['seat_contact_pattern'],
                        pattern_varied=y['seat_contact_pattern'],delta22=y['mpjpe22']-x['mpjpe22'],
                        delta_wrist=y['left_wrist']+y['right_wrist']-x['left_wrist']-x['right_wrist']))
            for k in list(items[0]):
                vals=[r for r in items if type(r[k]) in (int,float) and k not in ('index','calls','primary')]
                if vals:
                    tables['distribution'].append(dict(**meta,field=k,n=len(vals),max_index=max(vals,key=lambda r:r[k])['index'],
                        **stats([r[k] for r in vals])))
            for side in SIDES:
                for pair,count in Counter((('lift' if x['lift']==side else 'ground'),x[side+'_foot']) for x in items).items():
                    tables['foot_confusion'].append(dict(**meta,side=side,expected=pair[0],predicted=pair[1],n=count))
            for x,b in zip(items,base):
                assert x['uid']==b['uid']
                ident=dict(**meta,index=x['index'],lift=x['lift'])
                tables['seat_pattern_analysis'].append(dict(**ident,**{k:v for k,v in x.items() if 'seat' in k or '_state' in k}))
                tables['paired_differences'].append(dict(**ident,base=b['strict'],ablated=x['strict'],
                    same_strict_geometry_changed=x['strict']==b['strict'] and x['mpjpe22']!=b['mpjpe22'],
                    **{k:b[k]-x[k] for k in ('strict','mpjpe22','pelvis','left_wrist','right_wrist','solver_s','calls')}))
                if not x['strict']:
                    reasons=[k for k in ('action','feet_correct','hands','collision_free','body_clear','seat_min_ok') if not x[k]]
                    s=logs['A0' if arm=='A10' else arm][x['index']]['solver']
                    tables['failure_attribution'].append(dict(**ident,fail=reasons,new_vs_A0=b['strict'],
                        pre_pass=pre[x['index']]['strict'],route=x['applied'],choice=x['chosen'],cad=x['cad_hits'],body=x['body_hits'],
                        lower=s['lower'].get('dual_plantar_failure',{}).get('reason') if stage=='post' and arm!='A10' else None,
                        fallback=s.get('fallback_reason') if stage=='post' and arm!='A10' else None))
    for name,data in tables.items():
        table(name,data)
    for row in tables['ablation_matrix']:
        print(row['arm'],row['stage'],*[round(row[k],3) for k in ('strict','hands','feet_correct','collision_free','action','mpjpe22','seat_pattern_match','active_correct')])


if __name__=='__main__':
    main()
