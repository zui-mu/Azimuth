"""Public QC only. Sparse line-of-sight checks for horizontal interaction surfaces."""
from .manifest import *
from concurrent.futures import ThreadPoolExecutor

def measure(x):
    with np.load(R/x['mesh']) as m:
        v,f=m['vertices'],m['faces']
    cad=read(R/x['furniture'])
    cv,cf=a.parts_mesh(cad['collision_boxes'])
    cf=np.array(cf)-1
    tris=np.concatenate([v[f],np.array(cv)[cf[:,[0,1,2]]],np.array(cv)[cf[:,[0,2,3]]]])
    patches=dict(**cad['armrests'],seat=cad['seat_contact'])
    rows=[]
    for c in read(R/x['views']/'cameras.json'):
        def project(xyz):
            p=(xyz@np.asarray(c['R']).T+c['t'])@np.asarray(c['K']).T
            return p[...,:2]/p[...,2:],p[...,2]
        uv,z=project(tris)
        lo,hi=uv.min(1),uv.max(1)
        row=dict(id=x['parent_id'],camera=c['id'])
        for name,p in patches.items():
            samples=[[i,j,p['z']] for i,j in a.product(np.linspace(*p['x'],5)[1:-1],np.linspace(*p['y'],7)[1:-1])]
            points,depth=project(np.asarray(samples))
            count=0
            for (u,w),d in zip(points,depth):
                k=(lo[:,0]<=u)&(hi[:,0]>=u)&(lo[:,1]<=w)&(hi[:,1]>=w)
                b=uv[k]
                mat=np.concatenate([b.transpose(0,2,1),np.ones((len(b),1,3))],1)
                good=abs(np.linalg.det(mat))>1e-9
                weights=np.linalg.inv(mat[good])@[u,w,1.]
                closer=(weights/z[k][good]).sum(1)>1/(d-.0001)
                count+=int(not np.any(closer&(weights.min(1)>=-1e-8)))
            row[name]=count
        rows.append(row)
    return rows

if __name__=='__main__':
    rows=[x for split in ('train','development') for x in read(D/'manifests'/('inventory_'+split+'.json'))['rows'] if x['appearance']=='plain']
    with ThreadPoolExecutor(3) as pool:
        result=list(pool.map(measure,rows))
    table('quality/surface_visibility',[v for group in result for v in group])
    print({k:sum(any(r[k] for r in group) for group in result) for k in ['left','right','seat']})
