"""Create two new furniture instances and supported acceptance motions."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name('multifurniture_study')
sys.path.insert(0,str(PRIOR))
import build_cases as previous
from furniture import definition, parts_mesh, write
from azimuth.body import load_pose, save_pose

FRESH = {'bench_fresh':('fresh','bench',.421,1.04,.455),
         'bed_fresh':('fresh','bed',.448,1.20,1.73)}


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    previous.SIZES.update(FRESH)
    builder = previous.source.arms.make_builder(previous.PROJECT)
    rows = []
    for number,name in enumerate(FRESH):
        asset = definition(name)
        target = HERE/'furniture'/name
        write(target/'furniture.json',asset)
        vertices,faces = parts_mesh(asset['collision_boxes'])
        lines = ['v '+' '.join(f'{value:.9f}' for value in v) for v in vertices]
        lines += ['f '+' '.join(str(i+1) for i in face) for face in faces]
        (target/'furniture.obj').write_text('\n'.join(lines)+'\n',encoding='ascii')
        q,t = load_pose(previous.PROJECT/'model/seated_pose.npz')
        pilot = previous.PilotBuilder(builder.model,q,t,asset)
        mesh = previous.MeshTraining(builder.model,asset)
        for index in range(3):
            family = f'{name}_{index+1:02d}'
            rng = np.random.default_rng(np.random.SeedSequence([261120301,number,index]))
            cases,side = previous.family(pilot,mesh,rng,index+number)
            for action,(fitted,check,feet) in cases.items():
                v,j,p,t = fitted
                case = f'{family}_{action}'
                folder = HERE/'references/cases'/case/'reference'
                folder.mkdir(parents=True,exist_ok=True)
                save_pose(folder/'pose.npz',p,t)
                np.savez_compressed(folder/'mesh.npz',vertices=v,joints_m=j,faces=builder.model.faces)
                row = dict(id=case,split='fresh',furniture=name,action=action,family=family,height_mm=feet,
                    lifted_side=side if action=='combined' else action if action in previous.SIDES else None)
                write(folder/'quality.json',dict(**row,geometry=check))
                row['reference_sha256'] = {key:sha256((folder/key).read_bytes()).hexdigest()
                    for key in ('pose.npz','mesh.npz','quality.json')}
                rows.append(row)
            print(family,flush=True)
    write(HERE/'references/fresh.json',dict(examples=rows))


if __name__=='__main__':
    main()
