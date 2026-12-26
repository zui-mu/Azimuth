"""Metric SMPL-X reconstruction. Only q/t increments are optimizer variables."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .g1 import JOINT_IDS, NATIVE_AXIS, initial_pose, direct_bone,joints_at
from .consistency import TORSO

def basis(p,hip=False):
    def unit(v):
        if np.linalg.norm(v)<.04:raise ValueError("degenerate axis")
        return v/np.linalg.norm(v)
    lateral=[p[j+1]-p[j] for j in ([6] if hip else [0,6]) if np.isfinite(p[[j,j+1]]).all()]
    if not lateral:raise ValueError("missing lateral")
    z=unit(np.nanmean(p[:2],0)-np.nanmean(p[6:8],0))
    x=unit(np.mean(lateral,0))
    y=unit(np.cross(z,x))
    return np.column_stack((np.cross(y,z),y,z))

def frames(rest,pts,w):
    out={}
    ids=[i for i in TORSO if w[i]>0 and np.isfinite(pts[i]).all()]
    if len(ids)<3:return out
    for h,hip in [('H1',False),('H3',True)]:
        try:
            m=basis(pts,hip)@basis(rest,hip).T
            if np.isfinite(m).all():out[h]=m
        except ValueError:continue
    a,b=rest[ids],pts[ids]
    wt=w[ids]
    u,s,v=np.linalg.svd(((a-np.average(a,0,wt))*wt[:,None]).T@(b-np.average(b,0,wt)))
    if s[1]>s[0]*.003:
        out['H2']=v.T@np.diag([1,1,np.linalg.det(v.T@u.T)])@u.T
    return out

def seed(body,m,pts,w):
    pose=np.zeros((55,3),np.float32)
    pose[0]=Rotation.from_matrix(NATIVE_AXIS.T@m@NATIVE_AXIS).as_rotvec()
    for i in (6,7,8,9,0,1,2,3):
        if min(w[i],w[i+2])<=0:continue
        j=joints_at(body,pose)
        a,b=JOINT_IDS[i],JOINT_IDS[i+2]
        direct_bone(body,pose,a,j[a],j[b],pts[i+2]-pts[i])
    ids=np.array([i for i in TORSO if w[i]])
    offsets=pts[ids]-joints_at(body,pose)[np.array(JOINT_IDS)[ids]]
    weights=w[ids]
    t=np.median(offsets,0)
    for _ in range(3):
        t=np.average(offsets,0,weights/np.maximum(.03,np.linalg.norm(offsets-t,axis=1)))
    return pose,np.float32(NATIVE_AXIS.T@t)

def loss3(j,p,w):
    keep=(w>0)&torch.isfinite(p).all(1)
    d=(j[JOINT_IDS][keep]-p[keep])/.03
    return (w[keep]*(d.square().sum(1)/(1+d.square().sum(1)/4))).sum()/w[keep].sum().clamp_min(.1)

def predict(body,q,t):
    with torch.no_grad():
        v,j=body(torch.as_tensor(q),torch.as_tensor(t))
    return dict(q=q,t=t,joints=j.numpy(),vertices=v.numpy(),faces=body.faces)

def fit(body,review,full=True,metric=True,hip=False,fitter=None,start=None):
    c,tr,d,_=review
    pts,w=d['points_m'],d['reliability_3d']
    p3,w3=torch.tensor(pts,dtype=torch.float32),torch.tensor(w,dtype=torch.float32)
    target=c.fitting_targets(tr)
    ids=target.joint_indices
    if hip:target.weights[(ids==1)|(ids==2)]/=.12
    if metric:
        target.weights*=torch.tensor([max(.15,w[JOINT_IDS.index(int(i))]) for i in ids])
    history=[];states={}
    def solve(init,name,steps,mode,record=True):
        q,t=map(torch.from_numpy,init)
        delta=torch.zeros_like(q,requires_grad=True)
        shift=t.clone().requires_grad_()
        active=torch.zeros_like(q)
        if mode=='root':active[0]=1
        elif mode!='t':
            active[[0,1,2,3,6,9,16,17,18,19]]=1
            active[[4,5,7,8,10,11],0]=1
        opt=torch.optim.LBFGS([shift] if mode=='t' else [delta,shift],lr=.7,max_iter=steps,tolerance_grad=1e-6,line_search_fn='strong_wolfe')
        def objective():
            rot=q+delta*active if mode!='t' else q
            v,j=body(rot,shift,mesh=mode=='mask')
            a=target.loss(j);b=loss3(j,p3,w3)
            prior=7*delta.square().sum()+35*(shift-(torch.from_numpy(candidates['H0'][1]) if mode=='body' and not full else t)).square().sum()
            limit=60*(rot[[4,5],0].clamp(max=-.08)+.08).square().sum() if metric else 0
            sil=fitter.loss(v) if mode=='mask' else 0.
            # Pixel and metric evidence share a budget. Bounded metric term saturates for outliers.
            total=(.78*a+30*b if metric else a)+7*delta.square().sum()+35*(shift-(torch.from_numpy(candidates['H0'][1]) if mode=='body' and not full else t)).square().sum()+limit+sil
            return total,a,b,prior,limit,sil,j
        def closure():
            opt.zero_grad()
            loss=objective()[0]
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            values=objective()
            stat=opt.state[shift if mode=='t' else delta]
            r=(q+delta*active).numpy(),shift.detach().numpy()
            err=torch.linalg.norm(values[-1][JOINT_IDS]-p3,dim=1)
            row=dict(stage=name,iterations=stat['n_iter'],calls=stat['func_evals'],
                residual_mm=float(err[w3>0].mean()*1000),pixel_mean=float(target.residuals(values[-1])[0].norm(dim=1).mean()),
                **dict(zip(['total','pixel','metric','prior','limit','sil'],map(float,values[:-1]))))
            history.append(row)
            if record:states[name]=r
            return r,row['total']
    if start is None:
        q,t=initial_pose(body,tr)
        candidates={'H0':(q,t)} if q is not None else {}
        if full:
            for key,m in frames(joints_at(body,np.zeros((55,3),np.float32))[JOINT_IDS],pts,w).items():
                candidates[key]=seed(body,m,pts,w)
        if not candidates:raise ValueError("insufficient torso evidence")
        if full:
            scores={}
            for key,s in candidates.items():
                quick,e=solve(s,key,12,'root')
                bend=np.linalg.norm(s[0][3])
                scores[key]=e+14*bend*bend+1.5*np.linalg.norm(s[0][[1,2]])**2
            key=min(scores,key=scores.get)
            st=states[key]
        else:
            key='H0';scores={}
            st,_=solve(candidates[key],'translation',30,'t')
        states['initial']=candidates[key]
        st,_=solve(st,'body',80,'body')
    else:
        key='warm';scores={}
        st=start
    if fitter is not None:
        for i in range(4):
            fitter.refresh(predict(body,*st)['vertices'])
            st,_=solve(st,'contour'+str(i),25,'mask')
    result=predict(body,*st)
    if not all(np.isfinite(a).all() for a in result.values()):raise ValueError('nonfinite fit')
    return result,dict(history=history,root_selected=key,scores=scores),states
