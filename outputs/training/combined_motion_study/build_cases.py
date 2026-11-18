"""Build paired unilateral lifts and crossed arm-leg combinations."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name('full_body_pose_study')))
import build_data as generated
from azimuth.body import save_pose
from azimuth.case import write_json
from azimuth.expanded_poses import clearance_screen, sanity

SIDES = ('left','right')
DIRECTIONS = ('forward','high','side')
ACTIONS = ('base','left','right','reach','combined_same','combined_opposite')
COUNTS = {'expanded':18,'devel':4,'blind':6}
SEEDS = {'expanded':26111801,'devel':26111807,'blind':26111809}


def checked(builder, pose, translation, lifted=None):
    # Recover contact from small shape changes without moving the chair.
    ok, fitted, geometry = generated.settle(builder,pose,translation)
    if not ok:
        return None
    vertices,joints,pose,translation = fitted
    heights = {side:min(gaps.values()) for side,gaps in geometry['feet_gap_mm'].items()}
    for side,height in heights.items():
        if not (10. <= height <= 65. if side == lifted else -.1 <= height <= 5.):
            return None
    if lifted:
        other = SIDES[1-SIDES.index(lifted)]
        gap = geometry['seat_gap_mm'][other]
        if gap is None or gap > 5. or gap < -.1:
            return None
    if (not sanity(builder.model,pose,translation,vertices,joints,builder.pose)['passed']
            or not clearance_screen(builder.model,vertices)['passed']):
        return None
    return fitted,geometry,heights


def family(builder, rng, hand, direction):
    for attempt in range(55):
        spec = generated.arms.base_spec(rng)
        ground,_ = generated.arms.build_ground(builder,spec,0.,1.)
        pose,translation = ground[2].copy(),ground[3].copy()
        pose[0,1] += np.deg2rad(rng.uniform(-5.,5.))
        pose[3,0] += np.deg2rad(rng.uniform(0.,8.))
        pose[9,1] += np.deg2rad(rng.uniform(-10.,10.))
        translation[0] += rng.uniform(-.004,.004)
        start = checked(builder,pose,translation)
        if start is None:
            continue
        cases = {'base':start}
        for side in SIDES:
            lifted,residual = generated.lift_leg(builder,start[0],side,rng.uniform(13.,56.),
                                                   rng.uniform(-12.,44.),rng.uniform(-5.,6.))
            result = checked(builder,*lifted[2:],lifted=side)
            if result is None or np.abs(residual).max()>1.:
                break
            cases[side] = result
        if len(cases)!=3:
            continue
        try:
            reached,_,_ = generated.support.reach_with_support(builder,start[0],direction,hand,rng)
        except ValueError:
            continue
        reached = checked(builder,*reached[2:])
        if reached is None:
            continue
        cases['reach'] = reached
        for action,lift_side in (('combined_same',hand),('combined_opposite',SIDES[1-SIDES.index(hand)])):
            lower = cases[lift_side][0]
            pose = lower[2].copy()
            arm = list(generated.arms.ARMS[hand])
            pose[arm] = reached[0][2][arm]
            result = checked(builder,pose,lower[3],lifted=lift_side)
            if result is None:
                break
            cases[action] = result
        if len(cases)==len(ACTIONS):
            return cases,attempt
    raise RuntimeError(f'Unable to create supported {hand} {direction} family')


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    builder = generated.arms.make_builder(HERE.parents[2])
    for split,count in COUNTS.items():
        manifest = HERE/'references'/f'{split}.json'
        if manifest.exists():
            continue
        rows = []
        for index in range(count):
            name = f'paired_{split}_{index+1:02d}'
            hand = SIDES[index%2]
            direction = DIRECTIONS[(index//2 + (split!='expanded'))%3]
            rng = np.random.default_rng(np.random.SeedSequence([SEEDS[split],index]))
            cases,attempt = family(builder,rng,hand,direction)
            for action,(fitted,geometry,heights) in cases.items():
                vertices,joints,pose,translation = fitted
                identifier = f'{name}_{action}'
                folder = HERE/'references/cases'/identifier/'reference'
                folder.mkdir(parents=True,exist_ok=True)
                save_pose(folder/'pose.npz',pose,translation)
                np.savez_compressed(folder/'mesh.npz',vertices=vertices,joints_m=joints,faces=builder.model.faces)
                row = dict(id=identifier,split=split,family=name,action=action,height_mm=heights,
                    arm=hand if action in ('reach','combined_same','combined_opposite') else None,
                    direction=direction if action in ('reach','combined_same','combined_opposite') else None)
                write_json(folder/'quality.json',dict(**row,geometry=geometry))
                row['reference_sha256'] = {filename:generated.arms.sha256_file(folder/filename)
                    for filename in ('pose.npz','mesh.npz','quality.json')}
                rows.append(row)
            print(name,hand,direction,'attempt',attempt,flush=True)
        write_json(manifest,dict(examples=rows,seed=SEEDS[split]))


if __name__ == '__main__':
    main()
