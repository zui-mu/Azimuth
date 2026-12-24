"""Deterministic 3x3 authoring, no prediction inputs."""
import os,sys,json,time,hashlib
from pathlib import Path
from itertools import islice
import numpy as np
from . import author as a
R,C,D=[Path(os.environ[k]) for k in ('R','C','D')]
T=R/'model/smplx/SMPLX_NEUTRAL.npz'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rel=lambda p:p.relative_to(R).as_posix()
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,default=lambda y:y.tolist(),allow_nan=False),encoding='utf8')

def old():
    return [x for x in read(C/'manifest.json')['rows'] if x['split'] in ('train','validation')]

def design(i):
    return dict(family=f'd9_{i:02}',side=a.SIDES[i%2],level=['low','high'][i//2%2],
        split='train' if i<8 else 'development' if i<12 else 'sealed_holdout',
        seed=2026122400+i,dz=(i-8)*.00038,dy=(i-6)*.00045,dw=.0003+i*.0001)

def chair(spec):
    cad=read(C/f"furniture/contact_train_{spec['level']}/furniture.json")
    cad['id']=spec['family']+'_chair'
    for s,rail in cad['armrests'].items():
        rail['z']+=spec['dz']
        rail['x']=[rail['x'][0]-spec['dw'],rail['x'][1]+spec['dw']]
        rail['y']=[y+spec['dy'] for y in rail['y']]
        for b in cad['collision_boxes']:
            if b['name']=='armrest_'+s:
                b['min']=[rail['x'][0],rail['y'][0],rail['z']-.024]
                b['max']=[rail['x'][1],rail['y'][1],rail['z']]
            elif b['name'].startswith(s+'_') and b['name'].endswith('armrest_post'):
                for k in ['min','max']:
                    b[k][1]+=spec['dy']
                b['max'][2]+=spec['dz']
    return cad

def grid(body,ctx,cad,spec,n):
    q,t,meta=a.author_base(a,body,cad,spec['seed'],n)
    b=a.PilotBuilder(body,q,t,cad)
    side=spec['side']
    p=ctx.regions
    h=ctx.hand_measure
    rail=a.resting_pose(body,q,t,cad,side,p)
    hover=list(islice(a.hover_from_rail(a,rail,body,q,t,side,cad,p,h),2))
    if not hover: raise ValueError('hover')
    rng=np.random.default_rng(spec['seed']+n*100)
    legs={}
    for s in a.SIDES:
        legs[s]=[]
        guide=145*(meta['reference_lift_request_mm'][s]/28)**.5
        sign=rng.choice([-1,1])
        offsets=[sign*guide,-sign*guide,sign*(guide-14),-sign*(guide-14),32,-33,65,-69]
        if rng.random()<.25:
            offsets.insert(0,offsets.pop(int(rng.integers(4,8))))
        for offset in offsets:
            fit,err=a.lift_leg(b,a.tensors(b,q,t),s,meta['reference_lift_request_mm'][s],float(offset),rng.choice([-2.,3.]))
            if abs(err).max()<.5 and a.physical_pass(a.assess_mesh(fit[0],body.faces,cad,body.template)):
                legs[s].append((fit[2],float(offset)))
            if len(legs[s])==5: break
        if s==side: legs[s].sort(key=lambda item:abs(item[0][a.LEG_CHAIN[s][0],0]-q[a.LEG_CHAIN[s][0],0]))
    reason='no leg'
    for x,y in a.product(legs['left'][:4 if side=='left' else 1],legs['right'][:4 if side=='right' else 1]):
        choices=dict(left=x[0],right=y[0])
        def check(mode,poses):
            nonlocal reason
            for arm in poses:
                rows,reason=a.check_rows(b,q,t,arm,choices,side,mode,p,h,ctx.body_faces)
                if rows: return rows
        r=check('rail',[rail])
        if not r: continue
        o=check('hover',hover)
        if not o: continue
        f=check('thigh',islice(a.thigh_candidates(body,q,t,side,p,h,choices),55))
        if f:
            return dict(rail=r,hover=o,thigh=f),dict(**meta,proposal_mm=[x[1],y[1]])
    raise ValueError(str(reason or "thigh unreachable"))

def family(i):
    a.torch.set_num_threads(1)
    spec=design(i)
    cad=chair(spec)
    name=spec['family']
    path=D/'quality'/(name+'.json')
    if path.exists():
        for k,v in read(path)['hashes'].items(): assert sha(R/k)==v
        return
    body=a.BodyModel(T)
    ctx=a.make_context(body,a.palm_regions(body))
    folder=D/'furniture'/cad['id']
    save(folder/'furniture.json',cad)
    v,f=a.parts_mesh(cad['collision_boxes'])
    (folder/cad['mesh']).write_text('\n'.join('v %s %s %s'%tuple(pt) for pt in v)+'\n'+'\n'.join('f %s %s %s %s'%face for face in f))
    started=time.monotonic()
    failures=[]
    for n in range(20):
        try:
            g,m=grid(body,ctx,cad,spec,n)
            break
        except ValueError as exc:
            failures.append(str(exc))
            save(path.with_suffix('.partial'),failures)
    else:
        save(path,dict(spec=spec,failures=failures,rows=[],hashes={},seconds=time.monotonic()-started))
        return
    rows=[]
    files=list(folder.iterdir())
    for hand,gridrows in g.items():
        for foot,((v,j,q,t),review) in gridrows.items():
            key=f'{name}_{hand}_{foot}'
            dest=D/'references'/name/key
            dest.mkdir(parents=True,exist_ok=True)
            a.save_pose(dest/'pose.npz',q,t)
            np.savez_compressed(dest/'mesh.npz',vertices=v,joints_m=j,faces=body.faces)
            save(dest/'checks.json',review)
            files.extend(dest.iterdir())
            rows.append(dict(id=key,family=name,split=spec['split'],hand_side=spec['side'],hand_state=hand,
                foot_mode=foot,lift_side=None if foot=='planted' else foot,furniture_id=cad['id'],
                furniture=rel(folder/'furniture.json'),mesh=rel(dest/'mesh.npz'),pose=rel(dest/'pose.npz'),
                checks=rel(dest/'checks.json'),pose_sha256=hashlib.sha256(q.tobytes()+t.tobytes()).hexdigest()))
    save(path,dict(spec=spec,meta=m,rows=rows,failures=failures,seconds=time.monotonic()-started,
                   hashes={rel(p):sha(p) for p in files}))
    print(i,n,time.monotonic()-started,flush=True)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(family,range(16)))
