"""Course plots and projections onto existing camera images only."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image
from .scoring import D, Z, read, setup
from .runner import inputs
from azimuth.solver.refiner.visual_fidelity import _project

COLORS=['#18678f','#e16b3b','#00937e','#9f608b','#878641']


def data(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def chart(num,title,unit,labels,series):
    fig,ax=plt.subplots(figsize=(10,4.4),layout='constrained')
    x=np.arange(len(labels))
    w=.8/len(series)
    for n,(label,values) in enumerate(series.items()):
        bars=ax.bar(x+w*(n-(len(series)-1)/2),values,width=w,label=label,color=COLORS[n])
        if len(series)<=2:
            ax.bar_label(bars,fmt='%.3g',fontsize=8,padding=2)
    ax.set_xticks(x,labels)
    ax.set_ylabel(unit)
    ax.set_title(title,loc='left',pad=30,weight='bold')
    ax.legend(loc='lower left',bbox_to_anchor=(0,.985),ncol=5,frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.margins(y=.16)
    fig.savefig(D/f'plots/{num:02}.png',dpi=160)
    plt.close(fig)


def plots():
    (D/'plots').mkdir(exist_ok=True)
    rows=data('ablation_matrix')
    names=[f'A{i}' for i in range(11)]
    def matrix(group,k,stage='post'):
        return [float(next(r[k] for r in rows if r['arm']==a and r['stage']==stage)) for a in group]
    def both(group,k):
        return {stage:matrix(group,k,stage) for stage in ('pre','post')}
    chart(1,'Course strict success | 48 development records','percent',names,
          {s:np.array(v)*100/48 for s,v in both(names,'strict').items()})
    chart(2,'Mean 22-joint position error | 48 records','mm',names,both(names,'mpjpe22'))
    chart(3,'After search | 48 records','passes',names,
          {k:matrix(names,k) for k in ('hands','feet_correct','action','collision_free','body_clear')})
    for n,ids,desc in [(4,[2,1,0],'Local | raw, constant, learned'),(6,[6,5,0],'Decoder | bypass, zero, learned'),
                       (7,[10,7,8,0],'Search | neither, lower, upper, both')]:
        group=[names[i] for i in ids]
        chart(n,desc+' | 48 records','strict passes',group,both(group,'strict'))
    chart(5,'Active hand | 48 records','mean loss',['G0','G240'],
          {k:matrix(['A4','A0'],k) for k in ('active_nll','active_brier')})
    chart(13,'Gate decisions | 48 records','records',['G0','G240'],
          {k:matrix(['A4','A0'],k) for k in ('active_correct','route_changes')})
    chart(8,'Search transitions | 48 records','records',names,
          {k:[int(x[k]) for x in data('solver_contribution')] for k in ('gained','lost')})
    chart(9,'Seat | reference pattern vs bilateral window | 48 records','passes',names,
          {k:matrix(names,k) for k in ('seat_pattern_match','seat_bilateral')})
    chart(10,'Repeated pose | 12 pairs and macro over 36 poses','success (%)',names,
          {k:[100*np.mean([float(r[k]) if k=='strict_fraction' else r[k]=='True' for r in data(
              'unique_pose_results' if k=='strict_fraction' else 'appearance_sensitivity')
              if r['stage']=='post' and r['arm']==a]) for a in names]
           for k in ('strict_fraction','strict_plain','strict_varied')})
    rt=read(D/'runtime_summary.json')
    chart(11,'Inference and search | 48 records per arm','mean ms',names[:-1],
          {k:[1000*rt[a][k]['mean'] for a in names[:-1]] for k in ('first','solver')})
    chart(12,'Module calls | 48 records per arm, absent calls count as 0','mean ms',names[:-1],
          {k:[1000*rt[a].get(k,{}).get('mean',0) for a in names[:-1]] for k in ('local','regress','gate','decoder')})


def review():
    import io
    (D/'review').mkdir(exist_ok=True)
    parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
    for i,other in [(7,1),(17,9),(37,8),(40,7),(41,9)]:
        rec,tr,_,_,_=inputs(read(Z/'observations.json')[i])
        ctx=rec['visual_context']
        fig,axes=plt.subplots(3,3,figsize=(13,12),layout='constrained')
        for r,(cam,data_) in enumerate(zip(ctx['cameras'],tr.rgb_bytes)):
            image=Image.open(io.BytesIO(data_))
            for ax,(a,stage) in zip(axes[r],[(0,'pre'),(0,'post'),(other,'post')]):
                with np.load(D/f'A{a}/{i:03}.npz') as z:
                    j=z[stage+'_joints']
                p=np.array([_project(cam,pt,np.array(ctx['world_from_furniture'])) for pt in j[:22]])
                ax.imshow(image)
                for n,parent in enumerate(parents[1:],1):
                    ax.plot(*p[[n,parent]].T,'o-',ms=3,color='#f5be32' if n in [1,4,7,10,13,16,18,20] else '#00dbff')
                ax.axis('off')
                ax.set_title(f"{cam['id']}  ·  A{a} {stage}")
        fig.suptitle(f'Case {i} | Original RGB + predicted skeleton | yellow left, cyan right/central')
        fig.savefig(D/f'review/index{i}.png',dpi=140)
        plt.close(fig)


if __name__=='__main__':
    setup()
    plots()
    review()
