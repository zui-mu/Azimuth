"""Matched progressive/direct camera expansion for six fixed training poses."""
import argparse
import copy
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from azimuth.body import BodyModel
from azimuth.case import read_json
from azimuth.training.image_diagnostic import decode, evaluate_fixed, objective
from azimuth.training.pose_net import MultiViewPose
from azimuth.training.train_views import CrossedViews, atomic_json, atomic_write, normalization, save_estimate


def stage_index(step):
    if not 1 <= step <= 6000:
        raise ValueError('Expected supplemental step1..6000')
    return (step - 1) // 2000


def angular_gap(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def validate_azimuth_record(planned, recorded):
    if not np.isfinite(planned) or not np.isfinite(recorded) or angular_gap(planned,recorded)>1e-6:
        raise ValueError('Plan azimuth differs from calibrated dataset metadata')


def valid_triplet(triple, azimuths, minimum=25.):
    return len(triple) == 3 and len(set(triple)) == 3 and all(
        angular_gap(azimuths[a], azimuths[b]) >= minimum for a,b in combinations(triple, 2))


def sample_camera_triplet(ids, azimuths, rng, minimum=25.):
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError('At least three distinct cameras required')
    for _ in range(10000):
        triple = tuple(sorted(rng.sample(ids, 3)))
        if valid_triplet(triple, azimuths, minimum):
            return triple
    raise ValueError('No separated camera triple found within bounded sampling budget')


def validate_camera_plan(plan, pose_splits, camera_splits):
    poses = plan['pose_ids']
    if len(poses) != 6 or len(set(poses)) != 6 or not set(poses) <= set(pose_splits['train']):
        raise ValueError('Expected six distinct original TRAIN poses')
    stages = plan['stages']
    if len(stages) != 3 or len({s['name'] for s in stages}) != 3:
        raise ValueError('Expected three named camera stages')
    previous = set(plan['base_camera_ids'])
    if len(previous) != 3 or len(plan['base_camera_ids']) != 3:
        raise ValueError('Expected three original cameras')
    for size, stage in zip((12,48,144), stages):
        ids = stage['camera_ids']
        if len(ids) != size or len(set(ids)) != size or stage['camera_count'] != size or not previous <= set(ids):
            raise ValueError('Expected nested12/48/144 camera pools')
        previous = set(ids)
    groups = [previous]
    azimuths = plan['camera_azimuth_deg']
    minimum = plan['minimum_pair_azimuth_gap_deg']
    if minimum != 25.:
        raise ValueError('This protocol requires25deg minimum azimuth separation')
    for name in ('validation', 'assessment'):
        group = plan[name]
        ids = group['camera_ids']
        if len(ids) != 24 or len(set(ids)) != 24:
            raise ValueError('Expected24 distinct heldout camera IDs')
        triples = group['triplets']
        if (len(triples) != 24 or len({tuple(sorted(t)) for t in triples}) != 24
                or set(c for t in triples for c in t) != set(ids)
                or not all(valid_triplet(t, azimuths, minimum) for t in triples)):
            raise ValueError('Heldout triples must be distinct, separated and cover their camera pool')
        groups.append(set(ids))
    if any(a & b for a,b in combinations(groups,2)):
        raise ValueError('Training/validation/assessment camera IDs must be disjoint')
    if not set.union(*groups) <= set(camera_splits['train']):
        raise ValueError('All selected cameras must belong to the original TRAIN catalog')
    if not all(c in azimuths and np.isfinite(azimuths[c]) for c in set.union(*groups)):
        raise ValueError('Every selected camera requires finite azimuth metadata')


def validate_warm_start(config, plan, fingerprint, stats):
    if (config.get('training_pose_ids') != plan['pose_ids']
            or set(config.get('training_camera_ids', [])) != set(plan['base_camera_ids'])
            or config.get('dataset_manifest_sha256') != fingerprint
            or config.get('image_size') != [192,144] or config.get('camera_only') is not False):
        raise ValueError('Warm weights must match six poses, three anchors, RGB192×144 and dataset')
    if any(not torch.equal(config[key], value) for key,value in stats.items()):
        raise ValueError('Warm normalization/fixed pose does not match the six allowed labels')


def save_journal(path, state, network, optimizer, rng):
    payload = {**state, 'model_state':network.state_dict(), 'optimizer_state':optimizer.state_dict(),
               'camera_rng':rng.getstate(), 'torch_rng':torch.get_rng_state()}
    atomic_write(path, lambda stream:torch.save(payload, stream))


def restore_journal(path, identity, network, optimizer, rng):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['identity'] != identity:
        raise ValueError('Resume protocol identity mismatch')
    network.load_state_dict(state.pop('model_state'))
    optimizer.load_state_dict(state.pop('optimizer_state'))
    rng.setstate(state.pop('camera_rng'))
    torch.set_rng_state(state.pop('torch_rng'))
    return state


def aggregate_responses(rows, pose_ids):
    if not rows or any(len(r['correct']['per_pose_13_joint_mm']) != len(pose_ids) for r in rows):
        raise ValueError('Nonempty equally sized response rows required')
    result = {'triplet_count':len(rows), 'pose_count':len(pose_ids), 'sample_count':len(rows)*len(pose_ids)}
    for key in ('correct','swapped_vs_original','swapped_vs_donor','zero_image','training_mean_pose'):
        by_pose = np.mean([r[key]['per_pose_13_joint_mm'] for r in rows], axis=0)
        result[key] = {'mean_13_joint_mm':float(np.mean([r[key]['mean_13_joint_mm'] for r in rows])),
                       'mean_12_limb_mm':float(np.mean([r[key]['mean_12_limb_mm'] for r in rows])),
                       'by_pose_13_joint_mm':dict(zip(pose_ids, by_pose.tolist())),
                       'worst_pose_mean_13_joint_mm':float(max(by_pose))}
    result['donor_identity_accuracy'] = float(np.mean([a==b for r in rows for a,b in
        zip(r['swapped_nearest_pose_indices'], r['donor_indices'])]))
    return result


def evaluate_pool(network, data, body, config, plan, group):
    rows = []
    for triple in plan[group]['triplets']:
        batch = data.batch([(pose,triple) for pose in plan['pose_ids']], 'cpu')
        row = evaluate_fixed(network,batch,config,body)
        row['camera_ids'] = triple
        rows.append(row)
    return {'aggregate':aggregate_responses(rows,plan['pose_ids']), 'by_triplet':rows}


def checkpoint_payload(source, plan, variant, snapshot):
    index = stage_index(snapshot['step']) if variant == 'curriculum' else 2
    metadata = {k:v for k,v in source.items() if k != 'model_state'}
    return {**metadata, 'epoch':snapshot['step'], 'warm_start_epoch':source['epoch'],
            'model_state':snapshot['model_state'],
            'training_camera_ids':plan['stages'][index]['camera_ids'],
            'purpose':'six known poses; heldout-camera study', 'variant':variant,
            'validation_joint_mm':snapshot.get('validation_joint_mm')}


def publish_state(folder, state, source, plan, variant):
    if state['best'] is not None:
        weights = checkpoint_payload(source,plan,variant,state['best'])
        atomic_write(folder/'weights.pt',lambda f:torch.save(weights,f))
        atomic_json(folder/'validation_best.json',state['best']['validation'])
    for index, snapshot in state['stage_best'].items():
        weights = checkpoint_payload(source,plan,variant,snapshot)
        atomic_write(folder/f'stage_{int(index)+1}_best.pt',lambda f:torch.save(weights,f))
    for index, snapshot in state['stage_ends'].items():
        weights = checkpoint_payload(source,plan,variant,snapshot)
        atomic_write(folder/f'stage_{int(index)+1}_end.pt',lambda f:torch.save(weights,f))
    report = {'identity':state['identity'], 'completed_steps':state['step'], 'complete':state['step']==6000,
              'best_step':state['best']['step'] if state['best'] else None,
              'best_validation_joint_mm':state['best']['validation_joint_mm'] if state['best'] else None,
              'stage_best':{str(int(i)+1):{'step':s['step'],'validation_joint_mm':s['validation_joint_mm']}
                            for i,s in state['stage_best'].items()}, 'seconds':state['seconds']}
    atomic_json(folder/'training.json',report)
    atomic_json(folder/'curve.json',state['history'])


def train_run(args, data, body, plan, source, identity):
    folder = args.output/args.variant
    folder.mkdir(parents=True,exist_ok=args.resume)
    torch.manual_seed(2026)
    network = MultiViewPose()
    network.load_state_dict(source['model_state'])
    optimizer = torch.optim.AdamW(network.parameters(),lr=.001,weight_decay=.001)
    rng = Random(2026)
    journal = folder/'training_state.pt'
    if args.resume:
        state = restore_journal(journal,identity,network,optimizer,rng)
        publish_state(folder,state,source,plan,args.variant)
        if state['step']==6000:return
    else:
        state = {'identity':identity,'step':0,'history':[],'best':None,'stage_best':{},'stage_ends':{},'seconds':0.}
        atomic_json(folder/'identity.json',identity)
    prior_seconds=state['seconds'];start=perf_counter();loss_sum=np.zeros(2);count=0
    for step in range(state['step']+1,6001):
        phase = stage_index(step)
        stage = plan['stages'][phase if args.variant=='curriculum' else 2]
        triple = sample_camera_triplet(stage['camera_ids'],plan['camera_azimuth_deg'],rng)
        images,cameras,q,t = data.batch([(p,triple) for p in plan['pose_ids']],'cpu')
        network.train()
        loss, lp, lj = objective(network,images,cameras,source,body,q,t)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in network.parameters()):
            raise ValueError('Nonfinite training loss or gradient')
        optimizer.step();loss_sum += [lp.item(),lj.item()];count += 1
        if step%200==0:
            validation=evaluate_pool(network,data,body,source,plan,'validation')
            error=validation['aggregate']['correct']['mean_13_joint_mm']
            if not np.isfinite(error):raise ValueError('Nonfinite validation')
            snapshot={'step':step,'validation_joint_mm':error,'validation':validation,
                      'model_state':copy.deepcopy(network.state_dict())}
            if state['best'] is None or error<state['best']['validation_joint_mm']:
                state['best']=snapshot
            if str(phase) not in state['stage_best'] or error<state['stage_best'][str(phase)]['validation_joint_mm']:
                state['stage_best'][str(phase)]=snapshot
            if step%2000==0:
                state['stage_ends'][str(phase)]={k:v for k,v in snapshot.items() if k!='validation'}
            state['step']=step;state['seconds']=prior_seconds+perf_counter()-start
            state['history'].append({'step':step,'phase':phase+1,'training_camera_count':len(stage['camera_ids']),
                                     'loss_parameters':float(loss_sum[0]/count),'loss_joints':float(loss_sum[1]/count),
                                     'validation_joint_mm':error,'seconds':state['seconds']})
            loss_sum[:]=0;count=0
            save_journal(journal,state,network,optimizer,rng)
            publish_state(folder,state,source,plan,args.variant)
            print(args.variant,step,'cameras',len(stage['camera_ids']),'validation',round(error,4),
                  'best',round(state['best']['validation_joint_mm'],4),flush=True)


def evaluate_runs(args,data,body,plan,source,common_identity):
    reports={name:read_json(args.output/name/'training.json') for name in ('curriculum','direct')}
    for name,report in reports.items():
        if not report['complete'] or report['identity']!={**common_identity,'variant':name}:
            raise ValueError('Both matched training runs must finish before assessment')
    selected=min(('curriculum','direct'),key=lambda name:reports[name]['best_validation_joint_mm'])
    selection={'selected_run':selected,'criterion':'lowest validation mean13joint; tie favors curriculum',
               'validation_values':{n:r['best_validation_joint_mm'] for n,r in reports.items()},
               'selected_steps':{n:r['best_step'] for n,r in reports.items()},
               'weights_sha256':{n:sha256((args.output/n/'weights.pt').read_bytes()).hexdigest() for n in reports}}
    if (args.output/'evaluation.json').exists():
        raise FileExistsError('Assessment already exists; preserve completed results')
    if (args.output/'selection.json').exists() and read_json(args.output/'selection.json')!=selection:
        raise ValueError('Previously frozen validation selection differs')
    atomic_json(args.output/'selection.json',selection)
    network=MultiViewPose().eval()
    network.load_state_dict(source['model_state'])
    result={'selection':selection,'warm_baseline':evaluate_pool(network,data,body,source,plan,'assessment'),
            'runs':{},'scope':'same6trainingposes;24heldoutcameras/24triplets, no unseenpose claim'}
    chair=read_json(args.project/'model/chair.json')
    for name in ('curriculum','direct'):
        result['runs'][name]={'stages':{}}
        paths={'selected':args.output/name/'weights.pt',
               **{f'stage_{i}':args.output/name/f'stage_{i}_best.pt' for i in (1,2,3)}}
        for label,path in paths.items():
            config=torch.load(path,map_location='cpu',weights_only=True)
            if set(config['training_camera_ids']) & set(plan['assessment']['camera_ids']):
                raise ValueError('Assessment cameras present in checkpoint training pool')
            network.load_state_dict(config['model_state'])
            assessment=evaluate_pool(network,data,body,config,plan,'assessment')
            record={'step':config['epoch'],'training_camera_count':len(config['training_camera_ids']),
                    'weights_sha256':sha256(path.read_bytes()).hexdigest(),**assessment}
            if label!='selected':
                result['runs'][name]['stages'][label]=record
                continue
            result['runs'][name]['selected']=record
            triple=plan['demo']['camera_ids']
            images,cameras,q,t=data.batch([(p,triple) for p in plan['pose_ids']],'cpu')
            with torch.no_grad():
                _,pq,pt,_=decode(network,images,cameras,config,body)
                for i,pose in enumerate(plan['pose_ids']):
                    dest=args.output/name/'predictions'/pose
                    metrics=save_estimate(dest,body,chair,pq[i],pt[i],q[i],t[i])
                    metrics.update(pose_id=pose,camera_ids=triple)
                    atomic_json(dest/'metrics.json',metrics)
            print(name,'selected assessment',record['aggregate']['correct']['mean_13_joint_mm'],flush=True)
    atomic_json(args.output/'evaluation.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('train','evaluate'),required=True)
    for name in ('project','dataset','plan','source-weights','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--variant',choices=('curriculum','direct'))
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.mode=='train' and args.variant is None:parser.error('Training requires --variant')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    data=CrossedViews(args.project,args.dataset,(192,144))
    plan=read_json(args.plan)
    validate_camera_plan(plan,data.pose_splits,data.camera_splits)
    for name,value in plan['camera_azimuth_deg'].items():
        validate_azimuth_record(value,data.records[name]['capture']['azimuth_deg'])
    source=torch.load(args.source_weights,map_location='cpu',weights_only=True)
    stats,_=normalization(data,plan['pose_ids'],'cpu')
    validate_warm_start(source,plan,data.manifest_sha256,stats)
    identity={'plan_sha256':sha256(args.plan.read_bytes()).hexdigest(),
              'source_weights_sha256':sha256(args.source_weights.read_bytes()).hexdigest(),
              'dataset_sha256':data.manifest_sha256,'steps':6000,'steps_per_phase':2000,'eval_interval':200,
              'seed':2026,'threads':4,'torch_version':str(torch.__version__),
              'learning_rate':.001,'weight_decay':.001,'augmentation':False,'scheduler':None,
              'warm_start_epoch':source['epoch'],'image_size':[192,144]}
    body=BodyModel(args.project/'model/smplx/SMPLX_NEUTRAL.npz')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.mode=='train':train_run(args,data,body,plan,source,{**identity,'variant':args.variant})
    else:evaluate_runs(args,data,body,plan,source,identity)


if __name__=='__main__':main()
