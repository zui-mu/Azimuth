"""Aggregate sealed development scores without opening test records."""
from .score import *
from experiments.ablation.plots import plt,Image,_project
import io,csv

def summary_tables(rows):
    result=[]
    for n in ['A','B','Best',*names]:
        for s in ('pre','post'):
            part=[r for r in rows if r['step']==n and r['stage']==s]
            assert len(part)==108
            groups=list(group_rows(part))
            for k in ('family','chair','side','hand','foot','appearance'):
                groups.extend((k+'='+v,[r for r in part if r[k]==v]) for v in sorted({r[k] for r in part}))
            for side in SIDES:
                groups.append((side+'_thigh',[r for r in part if r['side']==side and r['hand']=='thigh']))
            for label,g in groups:
                refs={a:{r['i']:r for r in rows if r['step']==a and r['stage']==s} for a in ('A','B')}
                item=dict(model=n,stage=s,group=label,**summary(g,refs['A']))
                for a,base in refs.items():
                    for k in ('strict','body_clear','collision_free','hands','action','feet_correct'):
                        for sign in ('lost','gained','retained'):
                            item[a+'_'+k+'_'+sign]=sum(int((bool(base[r['i']][k]),bool(r[k]))=={'lost':(True,False),'gained':(False,True),'retained':(True,True)}[sign]) for r in g)
                    item[a+'_worst22']=max(r['mpjpe22']-base[r['i']]['mpjpe22'] for r in g)
                for k in ('armrest_intersections','active_hand_ok','left_hand_ok','right_hand_ok'):
                    item[k]=sum(int(x[k] or 0) for x in g)
                item['self_pairs']=sum(sum(x['body_hits'].values()) for x in g)
                for side in SIDES:
                    for k in ('shoulder','forearm_gap_mm','hand_gap_mm','thigh_second_mm','rail_second_mm'):
                        v=[x[side+'_'+k] for x in g if x[side+'_'+k] is not None]
                        item[side+'_'+k]=np.mean(v) if v else None
                result.append(item)
    return result

def images(rows,chosen):
    out=dest/'plots'
    out.mkdir(exist_ok=True)
    (dest/'review').mkdir(exist_ok=True)
    curves=list(csv.DictReader((dest/'training_curves.csv').open(encoding='utf-8-sig')))
    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for ax,k in zip(axes.flat,['base','teacher','geometry','grad']):
        for a in 'CD':
            ax.plot([float(x[k]) for x in curves if x['phase']=='formal' and x['arm']==a],label=a,lw=.9)
        ax.set_title(k);ax.legend()
    fig.savefig(out/'training.png');plt.close(fig)
    order=['A','B','Best',*names]
    for k in ['failures','strict']:
        fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
        for g in (['public','left_thigh','right_thigh'] if k=='failures' else ['hand=rail','hand=thigh','hand=hover','original','supp','development']):
            part=[x for x in rows if x['group']==g and x['stage']=='post']
            ax.plot(order,[x['n']-x['body_clear'] if k=='failures' else x['strict'] for x in part],marker='o',label=g)
        ax.legend();ax.set_title('Post refinement / '+k+' (count)')
        fig.savefig(out/(k+'.png'));plt.close(fig)
    rec=read(dest/'scored.json')
    hist={(r['step'],r['i']):r for r in rec if r['stage']=='post'}
    tests=[lambda a,b,c:not b['body_clear'] and c['body_clear'],lambda a,b,c:not c['body_clear'],lambda a,b,c:a['strict'] and not c['strict'],lambda a,b,c:not b['strict'] and c['strict'],lambda a,b,c:b['strict'] and not c['strict']]
    seen=set()
    for test in tests:
        for i in cfg['public']:
            if i in seen or not test(*(hist[n,i] for n in ['A','B',chosen['D']])):continue
            seen.add(i)
            job=jobs[i]
            tr=read_triplet(R/job['views'],R/job['furniture'])
            vc=read(R/job['observation'])['visual_context']
            fig,axes=plt.subplots(3,5,figsize=(18,9),layout='constrained')
            for axs,cam,image in zip(axes,vc['cameras'],tr.rgb_bytes):
                for ax,n in zip(axs,['A','B','Best',chosen['C'],chosen['D']]):
                    j=np.load(directory(n)/f'{i:03}.npz')['post_joints']
                    xy=np.asarray([_project(cam,p,np.array(vc['world_from_furniture'])) for p in j])
                    ax.imshow(Image.open(io.BytesIO(image)))
                    for line,color in [([12,13,16,18,20,25],'gold'),([12,14,17,19,21,40],'cyan')]:
                        ax.plot(*xy[line].T,'o-',color=color,ms=3)
                    ax.set_title(n+' | '+('pass' if hist[n,i]['strict'] else 'fail'))
                    ax.axis('off')
            fig.savefig(dest/f'review/{i:03}.png',dpi=120);plt.close(fig)
            break

def main():
    rows=read(dest/'scored.json')
    metrics=summary_tables(rows)
    table(dest/'checkpoint_end_to_end.csv',metrics)
    table(dest/'collision_analysis.csv',[{k:x[k] for k in ('step','i','stage','side','hand','body_clear','body_hits','cad_hits','collision_free','armrest_intersections','semantic','double_patch')} for x in rows])
    appearance=[]
    groups=defaultdict(list)
    for x in rows:groups[x['step'],x['stage'],x['pose']].append(x)
    for (n,s,p),pair in groups.items():
        a,b=pair
        j,k=[np.load(directory(n)/f"{r['i']:03}.npz")[s+'_joints'] for r in pair]
        dis=np.linalg.norm(j-k,axis=1)*1000
        appearance.append(dict(model=n,stage=s,pose=p,i=a['i'],other=b['i'],both=a['strict'] and b['strict'],wrist_mm=dis[20:22].mean(),j22_mm=dis[:22].mean()))
    table(dest/'appearance_consistency.csv',appearance)
    by={(x['model'],x['stage'],x['group']):x for x in metrics}
    chosen={}
    for n in names:
        x=by[n,'post','public']
        x['risk']=108-x['body_clear']+by[n,'post','original']['lost']
        x['eligible']=bool(not x['risk'] and x['worst22']<=5 and by[n,'post','development']['strict']>=33 and by[n,'pre','public']['strict']>=31)
    def rank(n):
        x=by[n,'post','public']
        return (not x['eligible'],0 if x['eligible'] else x['risk'],-x['strict'],-x['all_ok'] if x['eligible'] else 0,-by[n,'pre','public']['strict'],x['left_wrist']+x['right_wrist'],x['post_sum'])
    for a in 'CD':chosen[a]=min([n for n in names if n.startswith(a)],key=rank)
    emit(dest/'candidate_selection.json',dict(exploratory=chosen,order=sorted(names,key=rank),rows=[by[n,'post','public'] for n in names]))
    emit(dest/'runtime_summary.json',dict(training=read(dest/'frozen_parameter_check.json')['train_s'],seconds={n:[by[n,'post','public'][k] for k in ('pre_sum','post_sum')] for n in ['A','B','Best',*names]}))
    images(metrics,chosen)
if __name__=='__main__':main()
