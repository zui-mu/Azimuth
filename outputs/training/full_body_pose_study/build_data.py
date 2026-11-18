"""Generate grouped full-body reference motions for a calibrated seated study."""
from pathlib import Path
import sys
import numpy as np
import torch

STUDY=Path(__file__).resolve().parent
sys.path.insert(0,str(STUDY.with_name('direct_arm_pose_study')))
import build_direct_arm_references as arms
import resume_direct_arm_references as support
from build_lift_cases import lift_leg
from azimuth.body import save_pose
from azimuth.collision import assess_mesh
from azimuth.case import write_json

COUNTS={'train':16,'val':4,'test':8}
ACTIONS=('base','left','right','reach','lean','combined')
SEEDS={'train':1106201,'val':1106202,'test':1106203}

def quality(builder,q,t):
    v,j=builder.forward(q,t)
    g=assess_mesh(v,builder.model.faces,builder.chair,builder.model.template)
    minimum=min(x for x in g['seat_gap_mm'].values() if x is not None)
    passed=(g['ground_penetration_mm']<=.1 and g['maximum_sampled_penetration_mm']<=.1
            and not any(g['intersecting_triangles_by_component'].values())
            and not g['components_enclosed_by_human_mesh'] and -.1<=minimum<=5.)
    return passed,(v,j,q,t),g

def settle(builder,q,t):
    q=q.copy();t=t.copy()
    v,_=builder.forward(q,t)
    adjustment=max(0.,builder.chair['floor_z']+.0003-float(v[:,2].min()))
    t[1]+=adjustment
    return quality(builder,q,t)

@torch.no_grad()
def main():
    project=STUDY.parents[2];out=STUDY/'references';out.mkdir(parents=True,exist_ok=True)
    builder=arms.make_builder(project);rows=[]
    for split,count in COUNTS.items():
        for n in range(count):
            family=f'full_{split}_{n+1:02d}'
            rng=np.random.default_rng(np.random.SeedSequence([SEEDS[split],n]))
            for attempt in range(35):
                spec=arms.base_spec(rng)
                ground,_=arms.build_ground(builder,spec,0.,1.)
                q,t=ground[2].copy(),ground[3].copy()
                q[0,1]+=np.deg2rad(rng.uniform(-6,6))
                t[0]+=rng.uniform(-.006,.006);t[2]+=rng.uniform(-.006,.006)
                q[13:15]+=rng.uniform(-.025,.025,(2,3))
                q[20:22]+=rng.uniform(-.2,.2,(2,3))
                ok,ground,g=settle(builder,q,t)
                if not ok:continue
                cases={'base':(ground,g)}
                for side in ('left','right'):
                    candidate,_=lift_leg(builder,ground,side,rng.uniform(12,55),rng.uniform(-8,42),rng.uniform(-3,4))
                    passed,fitted,geom=settle(builder,candidate[2],candidate[3])
                    if not passed:break
                    cases[side]=(fitted,geom)
                if len(cases)!=3:continue
                side='left' if n%2==0 else 'right'
                try:reached,_,_=support.reach_with_support(builder,ground,'forward' if n%2 else 'high',side,rng)
                except ValueError:continue
                passed,reached,geom=settle(builder,reached[2],reached[3])
                if not passed:continue
                cases['reach']=(reached,geom)
                q,t=ground[2].copy(),ground[3].copy()
                q[3,0]+=np.deg2rad(rng.uniform(5,12));q[6,0]+=np.deg2rad(rng.uniform(3,7))
                q[9,1]+=np.deg2rad(rng.uniform(-12,12));q[12,1]+=np.deg2rad(rng.uniform(-10,10))
                passed,lean,geom=settle(builder,q,t)
                if not passed:continue
                cases['lean']=(lean,geom)
                q,t=cases['left' if n%2 else 'right'][0][2:]
                q=q.copy();t=t.copy()
                q[16:20]=reached[2][16:20]
                q[3,0]+=np.deg2rad(rng.uniform(3,7));q[9,1]+=np.deg2rad(rng.uniform(-8,8))
                passed,combined,geom=settle(builder,q,t)
                if not passed:continue
                cases['combined']=(combined,geom)
                break
            else:raise RuntimeError(f'Cannot construct family {family}')
            for action,(fitted,geom) in cases.items():
                v,j,q,t=fitted;name=f'{family}_{action}'
                folder=out/'cases'/name/'reference';folder.mkdir(parents=True,exist_ok=False)
                save_pose(folder/'pose.npz',q,t)
                np.savez_compressed(folder/'mesh.npz',vertices=v,faces=builder.model.faces,joints_m=j)
                row=dict(id=name,family=family,split=split,action=action,
                         height_mm={s:min(geom['feet_gap_mm'][s].values()) for s in ('left','right')})
                write_json(folder/'quality.json',dict(**row,geometry=geom))
                row['reference_sha256']={f:arms.sha256_file(folder/f) for f in ('pose.npz','mesh.npz','quality.json')}
                rows.append(row)
            print('generated',family,'attempt',attempt,flush=True)
        write_json(out/('examples_train.json' if split=='train' else 'examples_dev.json' if split=='val' else 'examples.json'),dict(examples=rows,seeds=SEEDS))

if __name__=='__main__':
    torch.set_num_threads(4)
    main()
