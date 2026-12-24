"""Join frozen policy decisions with independently scored candidate geometry."""
from .sweep import *
from training.evaluation.candidate_metrics import table,summary,group_rows
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
import csv

def main():
    scores=read(D/'scored.json')
    db={(x['step'],x['stage'],x['i']):x for x in scores}
    records=read(D/'candidate_execution_trace.json')
    selected=[];decisions=[];fail=[];runtime=[]
    for rec in records:
        i=rec['index']
        sec=rec['seconds']
        for policy in ('P0','P1','P2','P3','P4'):
            for stage in ('pre','post'):
                a,b=[db[n,stage,i] for n in (0,1200)]
                post=stage=='post'
                if policy in ['P0','P1']:
                    chosen,reason=('A' if policy=='P0' else 'B'),'single'
                elif post or policy=='P4':
                    chosen,reason=rec['choices'][policy]
                else:
                    from azimuth.solver.candidate_selection import select
                    chosen,reason=select(rec['pre']['A'],rec['pre']['B'],policy)
                x=dict(a if chosen=='A' else b)
                single=policy in ('P0','P1')
                dual=policy in ('P2','P3')
                if single:
                    elapsed=x['pre_s']+x['post_s']
                else:
                    elapsed=sec['load']+sec['forward']+sec['pre_check']
                    if post:elapsed=sec['dual'] if dual else sec['P4']
                if dual:
                    x['exact']=a['exact']+b['exact']
                    x['generated']=a['generated']+b['generated']
                x.update(policy=policy,chosen=chosen,reason=reason,elapsed=elapsed)
                selected.append(x)
                oracle=a['strict'] or b['strict']
                q=rec[stage][chosen]
                decisions.append(dict(i=i,stage=stage,policy=policy,chosen=chosen,reason=reason,
                    A=rec[stage]['A']['constraint_violations'],B=rec[stage]['B']['constraint_violations'],
                    both_invalid=all(rec[stage][k]['constraint_violations'] for k in 'AB'),
                    remaining=q['constraint_violations'],strict=x['strict'],oracle=oracle))
                fail.append(dict(i=i,stage=stage,policy=policy,group=x['group'],side=x['side'],hand=x['hand'],chosen=chosen,reason=reason,
                     oracle_miss=oracle and not x['strict'],both_fail=not oracle,A_only=a['strict'] and not b['strict'],
                     B_only=b['strict'] and not a['strict'],gain=x['strict'] and not a['strict'],lost=a['strict'] and not x['strict'],
                     errors=[f for f in ['action','feet_correct','hands','collision_free','body_clear'] if not x[f]]))
    table(D/'candidate_decisions.csv',decisions)
    table(D/'failure_analysis.csv',fail)
    table(D/'policy_rows.csv',selected)
    sums=[]
    for policy in ['P0','P1','P2','P3','P4']:
        for stage in ['pre','post']:
            part=[x for x in selected if x['policy']==policy and x['stage']==stage]
            for group,rows in group_rows(part):
                base={x['i']:db[0,stage,x['i']] for x in rows}
                s=summary(rows,base)
                s['oracle']=sum(bool(base[x['i']]['strict'] or db[1200,stage,x['i']]['strict']) for x in rows)
                s['gap']=s['oracle']-s['strict']
                s['calls']*=2 if policy in ('P2','P3') else 1
                s['B']=sum(x['chosen']=='B' for x in rows)
                s['solver_changes']=s['changed']
                s['time_s']=sum(x['elapsed'] for x in rows)
                s['median_s'],s['p95_s']=np.percentile([x['elapsed'] for x in rows],[50,95])
                s.update(policy=policy,stage=stage,group=group)
                by_pose=defaultdict(list)
                for x in rows:by_pose[x['pose']].append(x)
                delta=[]
                for v in by_pose.values():
                    if len(v)==2:
                        j=[np.load(T/x['chosen']/f"{x['i']:03}.npz")[stage+'_joints'][:22] for x in v]
                        delta.append(1000*np.linalg.norm(j[0]-j[1],axis=-1).mean())
                s['appearance_mm']=np.mean(delta) if delta else None
                sums.append(s)
                if stage=='post' and group=='public':
                    runtime.append(dict(policy=policy,total=s['time_s'],median=s['median_s'],p95=s['p95_s'],
                      backbone=len(rows),head_sets=len(rows)*(1 if policy in ('P0','P1') else 2),refine=s['calls'],
                      exact=s['exact'],generated=s['generated'],rss_max_mb=max(x['rss'] for x in records)/2**20 if policy not in ('P0','P1') else None))
    table(D/'candidate_policy_comparison.csv',sums)
    table(D/'runtime_comparison.csv',runtime)
    curves=list(csv.DictReader(open(D/'checkpoint_end_to_end.csv',encoding='utf-8-sig')))
    (D/'plots').mkdir(exist_ok=True)
    fig,axes=plt.subplots(3,2,figsize=(12,11))
    for ax,(group,key) in zip(axes.flat,[('development','wrist'),('original','wrist'),('public','body'),('public','pct'),('public','pct'),('original','lost')]):
        stages=['pre','post']
        if ax is axes[1,1]:stages=['pre']
        if ax is axes[2,0]:stages=['post']
        for stage in stages:
            seq=[x for x in curves if x['stage']==stage and x['group']==group]
            ys=[(float(x['left_wrist'])+float(x['right_wrist']))/2 if key=='wrist' else 108-int(x['body_clear']) if key=='body' else float(x[key]) for x in seq]
            ax.plot(range(0,1201,100),ys,'o-',label=stage)
        ax.legend();ax.set_title(group+' '+dict(wrist='wrist mm',body='self intersection count',pct='strict %',lost='lost vs A')[key])
    fig.tight_layout();fig.savefig(D/'plots/curves.png')
    (D/'review').mkdir(exist_ok=True)
    meta={x['sample_id']:x for x in read(L/'manifests/combined_development_v2.json')['rows']}
    ids=read(T/'score_ids.json')
    for rec in records:
        i=rec['index']
        if db[0,'post',i]['strict']==db[1200,'post',i]['strict'] and db[1200,'post',i]['body_clear']:continue
        path=R/jobs[i]['views']
        gt=np.load(R/meta[ids[i]]['mesh'])['joints_m']
        canvas=Image.new('RGB',(1536,768))
        for c,cam in enumerate(read(path/'cameras.json')):
            for row,arm in enumerate('AB'):
                im=Image.open(path/cam['image']).convert('RGB')
                draw=ImageDraw.Draw(im)
                for j,color in [(gt,'#63ffac'),(np.load(T/arm/f'{i:03}.npz')['post_joints'],'#fc5130')]:
                    p=(j@np.array(cam['R']).T+cam['t'])@np.array(cam['K']).T
                    for chain in [[20,18,16,13,9,14,17,19,21],[9,6,3,0,1,4,7],[0,2,5,8]]:
                        draw.line([tuple(p[v,:2]/p[v,2]) for v in chain],fill=color,width=2)
                draw.rectangle((0,0,510,21),fill='black')
                draw.text((4,3),f"{i} {arm} red vs GT green | P2 P3 P4: "+' '.join(rec['choices'][p][0] for p in ['P2','P3','P4']))
                canvas.paste(im,(512*c,384*row))
        canvas.save(D/'review'/f'{i:03}.jpg',quality=90)
if __name__=='__main__':main()
