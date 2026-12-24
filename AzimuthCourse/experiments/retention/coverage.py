"""Post-training diagnostic only. Use legal training rows and fixed step-zero S3."""
from .train import *
from training.losses.arm_torso_clearance import ArmTorsoClearance
import csv, ast

def run():
    make,initial,body,streams,rows,obj=init()
    m=make(initial)
    public=read(L/'manifests/combined_train_v2.json')['rows']
    counts=np.zeros(180,dtype=int)
    for r in csv.DictReader((D/'sampling_statistics.csv').open(encoding='utf-8-sig')):
        if r['arm']=='D' and r['phase']=='formal':
            ix=ast.literal_eval(r['public_indices'])
            counts[ix[(ix[0]//2+ix[8]//2)%2::2]]+=1
    assert counts.sum()==2400
    dense=ArmTorsoClearance(body)
    out=[]
    for i,a in enumerate(public):
        b={k:v[i:i+1] for k,v in streams[1].items()}
        pose,j=forward(m,body,b)
        verts=body(pose[0],b['t'][0])[0][None]
        g=read(R/a['geometry_checks'])
        row=dict(i=i,hand=a['hand_state'],side=a['hand_side'],appearance=a['appearance'],draws=int(counts[i]),
            rail_edge_mm=g.get('inner_rail_edge_gap_mm'),thigh_offset_mm=g.get('lateral_thigh_heel_offset_mm'))
        for label,fn in [('sample',obj.gap),('full',dense)]:
            if label=='full' and row['hand']!='thigh':
                for side in ('left','right'):row[label+side]=None
                continue
            val,details=fn(verts,obj.refs[i:i+1],torch.zeros(1,2,dtype=torch.long))
            for n,side in enumerate(('left','right')):
                row[label+side]=details['arm_'+side+'_loss'].item()
                if label=='sample':
                    grad=torch.autograd.grad(val,list(m.regressors[n].parameters()),retain_graph=True)
                    row['grad_'+side]=torch.cat([x.flatten() for x in grad]).norm().item()
        out.append(row)
    table(D/'geometry_coverage.csv',out)
if __name__=='__main__':run()
