"""Generate new rigid furniture and registered blind reference poses."""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name('multifurniture_study')))
import build_cases as source
import furniture
from azimuth.body import load_pose, save_pose

ASSETS = {'bench_direct_blind':('test','bench',.428,1.17,.451),
          'bed_direct_blind':('test','bed',.443,1.24,1.83)}


@torch.no_grad()
def build():
    furniture.HERE = HERE
    body = source.source.arms.make_builder(source.PROJECT).model
    p,t = load_pose(source.PROJECT/'model/seated_pose.npz')
    rows = []
    for index,(name,spec) in enumerate(ASSETS.items()):
        furniture.SIZES[name] = spec
        furniture.save_asset(name)
        asset = furniture.geometry(HERE/'furniture'/name)
        builder = source.PilotBuilder(body,p,t,asset)
        mesh = source.MeshTraining(body,asset)
        for n in range(3):
            family = f'{name}_{n+1:02d}'
            rng = np.random.default_rng(np.random.SeedSequence([542612,n,index]))
            groups,side = source.family(builder,mesh,rng,n+index)
            keep = ('base','reach','combined','right' if (n+index)%2 else 'left')
            for action in keep:
                (fit,checks,heights) = groups[action]
                vertices,joints,q,translation = fit
                case = f'{family}_{action}'
                dest = HERE/'references/cases'/case/'reference'
                dest.mkdir(parents=True,exist_ok=True)
                save_pose(dest/'pose.npz',q,translation)
                np.savez_compressed(dest/'mesh.npz',vertices=vertices,joints_m=joints,faces=body.faces)
                row = dict(id=case,furniture=name,family=family,action=action,height_mm=heights,
                           lifted_side=side if action=='combined' else action if action in ('left','right') else None)
                furniture.write(dest/'quality.json',dict(**row,geometry=checks))
                row['reference_sha256'] = {name:sha256((dest/name).read_bytes()).hexdigest()
                                           for name in ('pose.npz','mesh.npz','quality.json')}
                rows.append(row)
            print('built',family,flush=True)
    furniture.write(HERE/'references/blind.json',dict(examples=rows))


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    build()
