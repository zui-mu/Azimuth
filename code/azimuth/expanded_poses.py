"""Deterministic, anatomically constrained seated-pose geometry generation.

Engineering screening only: surface clearance is not a self-intersection proof.
Hand/facial axis angles are copied literally from the neutral seated reference.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from .body import BodyModel, MODEL_TO_CHAIR, load_pose, save_pose
from .case import read_json, write_json
from .collision import assess_mesh
from .pilot_poses import PilotBuilder

SEED = 2026
EVAL_JOINTS = [0, 1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21]
FAMILIES = ('low_open_hands', 'conversational_gesture', 'wide_open_gesture', 'asymmetric_gesture')


def specifications():
    """Assign independent base groups before any geometry inspection."""
    rng = np.random.default_rng(SEED)
    result = []
    for family_index, family in enumerate(FAMILIES):
        assignments = np.array(['train'] * 4 + ['validation', 'test'])
        rng.shuffle(assignments)
        for variation in range(6):
            result.append(dict(pose_id=f'seated_{len(result)+1:03d}', family=family,
                               family_index=family_index, variation=variation,
                               split=str(assignments[variation])))
    return result


def rodrigues(vector):
    angle = np.linalg.norm(vector)
    if angle < 1e-10:
        return np.eye(3)
    x, y, z = vector / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)


def fk(model, pose, translation):
    rotations = [rodrigues(pose[0])]
    positions = [model.rest_joints[0].numpy().astype(float)]
    offsets = model.joint_offsets.numpy()
    for i, parent in enumerate(model.parents, 1):
        positions.append(positions[parent] + rotations[parent] @ offsets[i-1])
        rotations.append(rotations[parent] @ rodrigues(pose[i]))
    return (np.array(positions) + translation) @ MODEL_TO_CHAIR.T


def fit_arm(model, pose, translation, side, upper_direction, flex_deg, bend_direction):
    """Fit shoulder ball rotation and a single native-Y elbow hinge to FK targets."""
    shoulder, elbow, wrist = (16,18,20) if side == 'left' else (17,19,21)
    sign = -1 if side == 'left' else 1
    j = fk(model, pose, translation)
    upper = np.asarray(upper_direction, float); upper /= np.linalg.norm(upper)
    bend = np.asarray(bend_direction, float)
    bend -= upper * np.dot(upper, bend); bend /= np.linalg.norm(bend)
    fore = upper*np.cos(np.deg2rad(flex_deg)) + bend*np.sin(np.deg2rad(flex_deg))
    target_elbow = j[shoulder] + upper*np.linalg.norm(j[elbow]-j[shoulder])
    target_wrist = target_elbow + fore*np.linalg.norm(j[wrist]-j[elbow])
    x = np.r_[pose[shoulder], np.deg2rad(flex_deg)]
    def residual(values):
        trial = pose.copy()
        trial[shoulder] = values[:3]
        trial[elbow] = [0, sign*values[3], 0]
        joints = fk(model, trial, translation)
        return np.r_[joints[elbow]-target_elbow, joints[wrist]-target_wrist]
    for _ in range(70):
        error = residual(x)
        if np.linalg.norm(error) < 0.0004:
            break
        step = 0.0005
        jac = np.stack([(residual(x+np.eye(4)[i]*step)-error)/step for i in range(4)], axis=1)
        delta = np.linalg.lstsq(np.vstack([jac, .001*np.eye(4)]), np.r_[-error, np.zeros(4)], rcond=None)[0]
        for scale in (1., .5, .25, .125):
            proposal = x + scale*np.clip(delta, -.3, .3)
            proposal[3] = np.clip(proposal[3], np.deg2rad(10), np.deg2rad(130))
            if np.linalg.norm(residual(proposal)) < np.linalg.norm(error):
                x = proposal; break
        else:
            break
    pose[shoulder] = x[:3]
    pose[elbow] = [0, sign*x[3], 0]
    pose[wrist] = [0, 0, 0]
    return {'target_elbow_m':target_elbow.tolist(), 'target_wrist_m':target_wrist.tolist(),
            'fit_residual_mm':float(np.linalg.norm(residual(x))*1000), 'elbow_flex_deg':float(np.rad2deg(x[3]))}


def arm_design(family, variation, side):
    sign = -1 if side == 'left' else 1
    k = variation
    if family == 0:
        outward, forward, down, flex = .14+.018*k, .08+.025*(k%3), -.27, max(32,25+12*k)
    elif family == 1:
        outward, forward, down, flex = .10+.025*(k%3), .07+.02*k, -.25, 65+12*k
    elif family == 2:
        outward, forward, down, flex = .24+.025*k, .04+.025*(k%3), -.15+.02*k, 32+12*k
    else:
        raised = (side == 'left') == (k%2 == 0)
        outward, forward, down, flex = ((.19, .11, -.11+.025*k, 105-5*k) if raised
                                        else (.18+.02*k, .07, -.27, 35+6*k))
    # Deliberate bilateral asymmetry in every composite base pose.
    if side == 'right':
        flex += 8 if k%2 == 0 else -9
        forward += .025
    return [sign*outward, forward, down], flex, [sign*.12, 1., .25]


def clearance_screen(model, vertices):
    labels = model.weights.numpy().argmax(axis=1)
    groups = {'left_distal':np.isin(labels,[18,20,*range(25,40)]),
              'right_distal':np.isin(labels,[19,21,*range(40,55)]),
              'torso_thighs':np.isin(labels,[0,1,2,3,4,5,6,9,12])}
    pairs = [('left_distal','torso_thighs'),('right_distal','torso_thighs'),('left_distal','right_distal')]
    distances = {}
    for a,b in pairs:
        va,vb=vertices[groups[a]],vertices[groups[b]]
        minimum = min(float(np.sqrt(((chunk[:,None]-vb[None])**2).sum(-1).min())) for chunk in np.array_split(va, max(1,len(va)//100)))
        distances[a+'__'+b] = 1000*minimum
    return {'minimum_vertex_surface_clearance_mm':distances,
            'passed':min(distances.values()) >= 8.,
            'limitation':'Full vertex-pair proximity screening, not triangle self-intersection or enclosure proof.'}


def sanity(model, pose, translation, vertices, joints, reference):
    rest=model.rest_joints.numpy()
    limb_errors=[abs(np.linalg.norm(joints[i]-joints[p])-np.linalg.norm(rest[i]-rest[p]))*1000 for i,p in enumerate(model.parents,1)]
    flex = [abs(float(np.rad2deg(pose[i,1]))) for i in (18,19)]
    passed=(np.isfinite(vertices).all() and np.isfinite(pose).all() and max(limb_errors)<.02
            and all(9.99<=f<=130.01 for f in flex) and np.max(np.abs(pose[[18,19]][:,[0,2]]))<1e-7
            and np.array_equal(pose[22:],reference[22:]) and np.linalg.norm(pose[15])<np.deg2rad(50))
    return {'passed':bool(passed),'max_limb_length_error_mm':float(max(limb_errors)),
            'elbow_flex_deg':flex,'bounds_type':'Engineering plausibility screening, not medical joint limits.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pilot-geometry',type=Path)
    parser.add_argument('--overwrite-candidates',action='store_true',help='Explicitly replace staged candidates; never use on reviewed data.')
    args=parser.parse_args(); torch.set_num_threads(4)
    model=BodyModel(args.model_dir/'smplx'/'SMPLX_NEUTRAL.npz')
    reference,translation=load_pose(args.model_dir/'seated_pose.npz')
    chair=read_json(args.model_dir/'chair.json'); builder=PilotBuilder(model,reference,translation,chair)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'manifest.json').exists() and not args.overwrite_candidates:
        raise FileExistsError('Output manifest exists; choose a fresh directory or explicitly overwrite staged candidates.')
    specs=specifications()
    manifest={'format_version':1,'complete':False,'seed':SEED,
              'pose_splits':{s:[x['pose_id'] for x in specs if x['split']==s] for s in ('train','validation','test')},
              'convention':'Neutral SMPL-X; literal reference finger/face rotations; use_pca=False; flat_hand_mean=True; wrists near neutral.',
              'source_sha256':{str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               (args.model_dir/'smplx'/'SMPLX_NEUTRAL.npz',args.model_dir/'seated_pose.npz',args.model_dir/'chair.json',Path(__file__))},
              'visual_review':'pending','self_intersection_audit':'pending independent triangle audit','poses':[]}
    write_json(args.output/'manifest.json',manifest)
    joint_sets=[]
    for spec in specs:
        k=spec['variation']; f=spec['family_index']; pose_id=spec['pose_id']
        lower=(3+2*k+(f%2)*3, -3+3*(k%3), [-40,35,-25,45,-10,50][k], [35,-40,45,-25,50,-10][k], 1+(k%3))
        v,j,p,t,report=builder.build(*lower,0)
        if not builder.validate(report):
            raise RuntimeError(f'{pose_id}: lower support fitting failed {report}')
        p[12,1] += np.deg2rad((-1 if k%2 else 1)*(5+2*k))
        p[15,1] += np.deg2rad((-1 if k%2 else 1)*(8+3*k))
        p[15,0] += np.deg2rad(-4+k*1.5)
        ik={side:fit_arm(model,p,t,side,*arm_design(f,k,side)) for side in ('left','right')}
        # SMPL-X pose correctives are global: changed arms slightly alter sole
        # vertices. Refit support with the complete pose, preserving arm hinges.
        support_builder=PilotBuilder(model,p,t,chair)
        v,j,p,t,_=support_builder.build(0,0,0,0,0,0)
        report=assess_mesh(v,model.faces,chair,model.template)
        checks={'chair_ground_support':report,'limb_sanity':sanity(model,p,t,v,j,reference),
                'targeted_self_clearance':clearance_screen(model,v), 'ik':ik}
        checks['passed']=bool(builder.validate(report) and checks['limb_sanity']['passed']
                              and checks['targeted_self_clearance']['passed'] and max(a['fit_residual_mm'] for a in ik.values())<3)
        save_pose(args.output/f'{pose_id}_pose.npz',p,t)
        np.savez_compressed(args.output/f'{pose_id}.npz',vertices=v,faces=model.faces,joints_m=j,pose_native=p,translation_native_m=t)
        row={**spec,'group_id':pose_id,'geometry':f'{pose_id}.npz','pose':f'{pose_id}_pose.npz','checks':checks,
             'provenance':{'generator':'expanded_poses.py','seed':SEED,'support_changes':lower,
                           'arm_method':'Designed FK elbow/wrist targets; shoulder rotation and native-Y elbow hinge IK',
                           'repairs':['Full-pose support refit after arm/head changes'], 'split_assigned_before_qa':True}}
        row['sha256']={name:hashlib.sha256((args.output/row[name]).read_bytes()).hexdigest() for name in ('geometry','pose')}
        manifest['poses'].append(row);joint_sets.append(j[EVAL_JOINTS])
        write_json(args.output/'manifest.json',manifest)
        print(pose_id, 'PASS' if checks['passed'] else 'FAIL', checks['targeted_self_clearance']['minimum_vertex_surface_clearance_mm'], flush=True)
    joint_sets=np.asarray(joint_sets)
    distances=np.linalg.norm(joint_sets[:,None]-joint_sets[None,:],axis=-1).mean(-1)*1000
    distances+=np.eye(len(specs))*1e9
    manifest['diversity']={'joint_indices':EVAL_JOINTS,'minimum_new_pair_mean_joint_distance_mm':float(distances.min()),
                           'nearest_new_mean_joint_distance_mm':distances.min(axis=1).tolist()}
    if args.pilot_geometry:
        old=np.stack([np.load(p)['joints_m'][EVAL_JOINTS] for p in sorted(args.pilot_geometry.glob('pilot_*.npz')) if not p.stem.endswith('_pose')])
        d=np.linalg.norm(joint_sets[:,None]-old[None,:],axis=-1).mean(-1)*1000
        manifest['diversity']['nearest_old_mean_joint_distance_mm']=d.min(axis=1).tolist()
    manifest['numerical_checks_passed']=all(p['checks']['passed'] for p in manifest['poses'])
    # Final completion is set by the independent visual and triangle audit owner.
    write_json(args.output/'manifest.json',manifest)
    print(manifest['diversity'],flush=True)


if __name__=='__main__':
    main()
