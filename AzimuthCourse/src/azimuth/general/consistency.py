"""Bilateral chain assignment on the original camera rays. Metric, no pose class."""
from itertools import product, combinations
import numpy as np
from .g1 import POINT_NAMES, JOINT_IDS, ObservationContract, triangulate_point
from .cp2 import guarded_triangulation, depth_sigma_mm

EDGES = [(0,2),(1,3),(2,4),(3,5),(6,8),(7,9),(8,10),(9,11),(0,1),(6,7),(0,6),(1,7)]
TORSO = [0,1,6,7]
def length(x,a,b):
    return np.linalg.norm(x[a]-x[b])

def xyz(tr):
    return np.array([tr[n]['point_m'] if tr[n]['point_m'] is not None else [np.nan]*3 for n in POINT_NAMES])

def remap(c,assignment):
    i = np.arange(3)[:,None],assignment
    return ObservationContract(c.cameras,c.uv_px[i],c.valid[i],c.raw_confidence[i],c.final_reliability[i])

def joint(c,j,mask=None):
    ok=c.effective_valid()[:,j].copy()
    if mask is not None:
        ok &= mask
    return triangulate_point(c.cameras,c.uv_px[:,j],c.final_reliability[:,j],ok)

def cost(c,j,row):
    if row['point_m'] is None:
        return 5.
    total=0.
    for v,cam in enumerate(c.cameras):
        if not c.effective_valid()[v,j]:
            continue
        p,z=cam.project(row['point_m'])
        e=np.linalg.norm(p-c.uv_px[v,j])
        total+=min(2.,e/12)*(.5+c.final_reliability[v,j]) if z>0 else 4.
        if cam.id not in row['support']:
            total+=.45
    return total+.25*(3-len(row['support']))+max(0,12-row['parallax_deg'])/6

def solve_chain(c,tr,rest,chain):
    """Enumerate 8 masks per level and minimise the joint path over elbow+wrist or knee+ankle."""
    a,b,d=chain
    rows=[]
    for level in chain:
        options=[]
        # A trial cannot make a missing side observable by borrowing its
        # contralateral observations. Require a resolved proximal reference.
        paired = (level!=a and np.all(c.effective_valid()[:,level:level+2].sum(0)>=2)
                  and any(tr[POINT_NAMES[i]]['point_m'] is not None for i in (a,a+1)))
        for bits in product(range(2),repeat=3) if paired else [(0,0,0)]:
            ix=np.tile(np.arange(12),(3,1))
            for v,flag in enumerate(bits):
                if flag: ix[v,level:level+2]=[level+1,level]
            o=remap(c,ix)
            pair=[]
            for j in (level,level+1):
                base=tr[POINT_NAMES[j]] if not sum(bits) else joint(o,j)
                alts=[base]
                if level!=a and o.effective_valid()[:,j].all():
                    alts.extend(joint(o,j,np.arange(3)!=v) for v in range(3))
                pair.append([(r,cost(o,j,r)) for r in alts])
            for l,r in product(*pair):
                pts=[None if k[0]['point_m'] is None else np.asarray(k[0]['point_m']) for k in (l,r)]
                options.append((l[1]+r[1]+.58*sum(bits),pts,bits,[l[0],r[0]]))
        rows.append(options)
    def link(i,x,y):
        val=.16*sum(m!=n for m,n in zip(x[2],y[2]))
        for side,(p,q) in enumerate(zip(x[1],y[1])):
            if p is None or q is None: continue
            e=abs(np.linalg.norm(p-q)/length(rest,i+side,i+2+side)-1)
            val+=min(10.,max(0.,e-.08)*12)
        # Collapse of both proximal observations leaves global limb identity ambiguous.
        # Use the other girdle only for this degeneracy, as soft evidence.
        if i==a and all(p is not None for p in (*x[1],*y[1])):
            other=6 if a==0 else 0
            pp=xyz(tr)
            axis=pp[other]-pp[other+1]
            if np.linalg.norm(x[1][0]-x[1][1])<.55*length(rest,a,a+1) and np.linalg.norm(axis)>.7*length(rest,other,other+1):
                val+=2.0*np.clip(-(y[1][0]-y[1][1])@axis/np.linalg.norm(axis)/length(rest,a,a+1),0,1)
        return val
    first=rows[0][0]
    initial=link(a,first,rows[1][0])+link(b,rows[1][0],rows[2][0])+rows[1][0][0]+rows[2][0][0]
    # Deduplicate identical supports before comparing independent assignments.
    def unique(pool):
        seen=set()
        for opt in pool:
            key=opt[2],tuple(tuple(r['support']) for r in opt[3])
            if key not in seen:
                yield opt
                seen.add(key)
    paths={}
    for x,y in product(unique(rows[1]),unique(rows[2])):
        key=x[2],y[2]
        score=x[0]+y[0]+link(a,first,x)+link(b,x,y)
        if key not in paths or score<paths[key][0]: paths[key]=(score,x,y)
    ranked=sorted(paths.values(),key=lambda p:p[0])
    best,x,y=ranked[0]
    gap=ranked[1][0]-best if len(ranked)>1 else 0.
    accepted=initial-best>1.35 and gap>.24
    return accepted,(x,y),dict(chain=chain,gain=initial-best,gap=gap,accepted=accepted,proposed=[x[2],y[2]])

def reconstruct(c,body,fix=True,protect=None,cad=None):
    rest=body.rest_joints.numpy()[JOINT_IDS]
    tr={n:joint(c,j) for j,n in enumerate(POINT_NAMES)}
    votes={}
    if protect is not None:
        tr,votes=guarded_triangulation(c.cameras,protect.uv_px,protect.final_reliability,protect.effective_valid(),
            c.uv_px,c.final_reliability,c.effective_valid(),c.raw_confidence,tier=1)
    assignment=np.tile(np.arange(12),(3,1))
    review=[]
    if fix:
        start=xyz(tr)
        for chain in ([0,2,4],[6,8,10]):
            err=[abs(length(start,j,j+2)/length(rest,j,j+2)-1) for j in range(chain[0],chain[1]+2)]
            if not any(e>.2 or not np.isfinite(e) for e in err): continue
            accept,choices,log=solve_chain(c,tr,rest,chain)
            review.append(log)
            if accept:
                for j,opt in zip(chain[1:],choices):
                    for v,flag in enumerate(opt[2]):
                        if flag:assignment[v,j:j+2]=[j+1,j]
                    for side,r in enumerate(opt[3]):tr[POINT_NAMES[j+side]]=r
        c=remap(c,assignment)
    pts=xyz(tr)
    residual=np.array([length(pts,a,b)/length(rest,a,b)-1 for a,b in EDGES])
    bad=np.zeros(12)
    for k,(a,b) in enumerate(EDGES[:8]):
        if np.isfinite(residual[k]):bad[b]=abs(residual[k])
    if fix:
        for j in range(12):
            if bad[j]>.4 and not (j in [2,3,8,9] and bad[j+2] and bad[j+2]<.2):
                tr[POINT_NAMES[j]]=dict(point_m=None,support=[],status='bone_outlier',parallax_deg=None)
    pts=xyz(tr)
    valid=np.isfinite(pts).all(1)
    support=np.zeros((12,3),bool)
    repro=np.full((12,3),np.nan)
    occ=np.zeros_like(support)
    par=np.zeros(12)
    weights=np.zeros(12)
    for j,n in enumerate(POINT_NAMES):
        row=tr[n]
        if not valid[j]:continue
        cams=c.cameras
        for v,cam in enumerate(cams):
            support[j,v]=cam.id in row['support']
            if c.valid[v,j]:
                repro[j,v]=np.linalg.norm(cam.project(pts[j])[0]-c.uv_px[v,j])
                if cad is not None:
                    from .b2_physics import blocked_by_cad
                    occ[j,v]=blocked_by_cad(-cam.R.T@cam.t,pts[j],cad.triangles)
        used=np.where(support[j])[0]
        par[j]=row['parallax_deg'] or 0
        sigma=depth_sigma_mm([cams[v] for v in used],pts[j],cams[0]) or 400
        weights[j]=np.clip(np.mean(c.final_reliability[used,j]) * (1 if len(used)==3 else .78)
            *min(1,par[j]/18)*np.exp(-np.mean(repro[j,used])/10)/(1+(sigma/90)**2)
            *(.3 if bad[j]>.2 else 1)*(.7 if occ[j,used].any() else 1),.015,1)
    data=dict(points_m=pts,valid_3d=valid,reliability_3d=weights,support_views=support,
        reprojection_px=repro,parallax_deg=par,bone_residual=residual,assignment=assignment,
        corrected_uv_px=c.uv_px,confidence=c.final_reliability,valid=c.effective_valid(),occluded=occ,
        rejection_reason=np.array(['' if valid[j] else tr[n]['status'] for j,n in enumerate(POINT_NAMES)]),
        joint_names=POINT_NAMES,joint_ids=JOINT_IDS)
    return c,tr,data,dict(chains=review,guard=votes)
