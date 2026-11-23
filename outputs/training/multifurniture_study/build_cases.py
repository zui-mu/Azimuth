"""Generate supported multiview reference poses on the exact furniture parts."""
import sys

import numpy as np
import torch

from furniture import HERE, PROJECT, SIZES, geometry, read, save_asset, write

sys.path.insert(0,str(HERE.with_name('full_body_pose_study')))
import build_data as source
from azimuth.body import load_pose, save_pose
from azimuth.expanded_poses import clearance_screen, fit_arm, sanity
from azimuth.pilot_poses import PilotBuilder
from azimuth.training.mesh_training import MeshTraining
from support_solver import fit_support

SIDES = ('left','right')
COUNT = {'train':4,'val':2,'test':3}


def acceptable(builder, q, t, lifted=None):
    try:
        ok,fitted,checks = source.settle(builder,q,t)
    except ValueError:
        return None
    v,j,q,t = fitted
    feet = {side:min(gaps.values()) for side,gaps in checks['feet_gap_mm'].items()}
    if not ok or not all(9.5<=feet[s]<=66. if s==lifted else -.1<=feet[s]<=5. for s in SIDES):
        return None
    if lifted:
        planted = SIDES[1-SIDES.index(lifted)]
        gap = checks['seat_gap_mm'][planted]
        if gap is None or not -.1<=gap<=5.:
            return None
    if (not sanity(builder.model,q,t,v,j,builder.pose)['passed']
            or not clearance_screen(builder.model,v)['passed']
            or np.abs(np.rad2deg(q[[4,5],0])).max()>135.):
        return None
    return fitted,checks,feet


def settle(builder, mesh, q, t, lifted=None, height=0.):
    original = acceptable(builder,q,t,lifted)
    if original is not None:
        return original
    desired = [height/1000. if side==lifted else .0009 for side in SIDES]
    support = tuple(side for side in SIDES if side!=lifted) if lifted else ()
    for offset in (0.,.030):
        initial = t.copy()
        initial[2] += offset
        pose,trans = fit_support(mesh,torch.from_numpy(q),torch.from_numpy(initial),desired,
                                 seated_sides=support,reference=True)
        result = acceptable(builder,pose.numpy(),trans.numpy(),lifted)
        if result is not None:
            return result
    return None


def family(builder, mesh, rng, index):
    hand = SIDES[index%2]
    direction = ('forward','side','high')[index%3]
    for _ in range(46):
        control = source.arms.base_spec(rng)
        ground,_ = source.arms.build_ground(builder,control,0.,.88)
        start = settle(builder,mesh,*ground[2:])
        if start is None:
            continue
        cases = {'base':start}
        for side in SIDES:
            height = rng.uniform(12.,48.)
            lifted,_ = source.lift_leg(builder,start[0],side,height,rng.uniform(-10.,30.),rng.uniform(-3.,4.))
            checked = settle(builder,mesh,*lifted[2:],lifted=side,height=height)
            if checked is None or abs(checked[2][side]-height)>2.5:
                break
            cases[side] = checked
        if len(cases)!=3:
            continue
        for _ in range(10):
            q,t = start[0][2].copy(),start[0][3].copy()
            q[3,0] += np.deg2rad(rng.uniform(2.,8.))
            q[9,1] += np.deg2rad(rng.uniform(-8.,8.))
            elbow = source.arms.options_for(rng,direction,hand)
            result = fit_arm(builder.model,q,t,hand,*elbow)
            q[source.arms.ARMS[hand][-1]] = start[0][2][source.arms.ARMS[hand][-1]]
            reach = settle(builder,mesh,q,t)
            if reach is None or result['fit_residual_mm']>3.:
                continue
            lift_side = hand if index%3 else SIDES[1-SIDES.index(hand)]
            q,t = cases[lift_side][0][2].copy(),cases[lift_side][0][3].copy()
            upper = [3,9,*source.arms.ARMS[hand]]
            q[upper] = reach[0][2][upper]
            combined = settle(builder,mesh,q,t,lifted=lift_side,height=cases[lift_side][2][lift_side])
            if combined is not None:
                return dict(**cases,reach=reach,combined=combined),lift_side
    raise RuntimeError(f'Could not make a supported family on {builder.chair["id"]}')


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    seed_body = source.arms.make_builder(PROJECT)
    rows = {split:[] for split in COUNT}
    for ordinal,name in enumerate(SIZES):
        save_asset(name)
        asset = geometry(HERE/'furniture'/name)
        split = asset['split']
        q,t = load_pose(PROJECT/'model/seated_pose.npz')
        builder = PilotBuilder(seed_body.model,q,t,asset)
        mesh = MeshTraining(seed_body.model,asset)
        for index in range(COUNT[split]):
            rng = np.random.default_rng(np.random.SeedSequence([26111930,ordinal,index]))
            cases,lifted = family(builder,mesh,rng,index+ordinal)
            family_id = f'{name}_{index+1:02d}'
            for action,(fitted,check,feet) in cases.items():
                vertices,joints,q,t = fitted
                case = f'{family_id}_{action}'
                folder = HERE/'references/cases'/case/'reference'
                folder.mkdir(parents=True,exist_ok=True)
                save_pose(folder/'pose.npz',q,t)
                np.savez_compressed(folder/'mesh.npz',vertices=vertices,joints_m=joints,faces=seed_body.model.faces)
                row = dict(id=case,family=family_id,furniture=name,split=split,action=action,height_mm=feet,
                    lifted_side=lifted if action=='combined' else action if action in SIDES else None,
                    seat_sides=[side for side in SIDES if check['seat_gap_mm'][side] is not None and
                                -.1<=check['seat_gap_mm'][side]<=5.])
                write(folder/'quality.json',dict(**row,geometry=check))
                row['reference_sha256'] = {file:source.arms.sha256_file(folder/file) for file in ('pose.npz','mesh.npz','quality.json')}
                rows[split].append(row)
            print(family_id,flush=True)
    for split,items in rows.items():
        write(HERE/'references'/f'{split}.json',dict(examples=items))


if __name__=='__main__':
    main()
