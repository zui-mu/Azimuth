"""Evaluate the same seated pose under independent RGB scene changes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.with_name('foot_contact_study')
MODEL = HERE.with_name('view_consistency_study')
sys.path.insert(0,str(MODEL))
from study_data import digest, feet, read, write
from train_views import load_checkpoint
from evaluate_views import readings
from solve import baseline_fit

STYLES = ('base','wall_warm','wall_cool','light_low','light_high','prop_planter','prop_storage')
FACTORS = {'background':STYLES[1:3], 'lighting':STYLES[3:5], 'props':STYLES[5:7]}


def verify():
    capture = read(HERE/'captures/manifest.json')
    rows = read(HERE/'references.json')['examples']
    assert len(rows)==12 and capture['inputs']==84 and len(capture['images'])==252
    assert capture['projection_error_px']<.01
    assets = {name:feet.geometry(REFERENCES/'furniture'/name)
              for name in {row['furniture'] for row in rows}}
    assert Counter(a['kind'] for a in assets.values())=={'bench':1,'bed':1}
    baseline_same = 0
    pixel_changes = {label:[] for label in STYLES[1:]}
    for row in rows:
        ref = REFERENCES/'references/cases'/row['id']/'reference'
        for name,checksum in row['reference_sha256'].items():
            assert digest(ref/name)==checksum,row['id']
        shape = read(ref/'quality.json')['geometry']
        assert feet.previous.clear(shape) and -.1<=feet.previous.seat_gap(shape)<=5.
        kind = assets[row['furniture']]['kind']
        records = capture['rigs'][kind]
        source = REFERENCES/'captures/plain/cases'/row['id']/'views'
        base = folder_for(row,'base')
        registration = read(source/'registration.json')
        assert records==read(source/'cameras.json')
        for condition in STYLES:
            folder = folder_for(row,condition)
            assert read(folder/'registration.json')==registration
            assert read(folder/'cameras.json')==records
            for record in records:
                path = folder/record['image']
                key = path.relative_to(HERE).as_posix()
                assert digest(path)==capture['images'][key]
                with Image.open(path) as picture:
                    assert picture.size==(512,384)
                    if condition=='base':
                        baseline_same += int(digest(path)==digest(source/record['image']))
                    else:
                        with Image.open(base/record['image']) as first:
                            diff = np.abs(np.asarray(first,dtype=np.int16)-np.asarray(picture,dtype=np.int16))
                            pixel_changes[condition].append((float(diff.mean()),int((diff.max(-1)>=15).sum())))
    assert all(max(p for _,p in x)>=128 for x in pixel_changes.values())
    return rows,assets,dict(old_baseline_identical=baseline_same,
                           rgb_difference={name:dict(mean=float(np.mean([v for v,_ in numbers])),
                               frames_with_visible_change=sum(p>=128 for _,p in numbers))
                               for name,numbers in pixel_changes.items()})


def folder_for(row,condition):
    return HERE/'captures'/condition/row['id']/'views'


def joints_for(name):
    with np.load(REFERENCES/'references/cases'/name/'reference/mesh.npz') as data:
        return data['joints_m']


def arm_rel(j):
    return j[[20,21]]-j[[16,17]]


def pose_measurement(joints, actual, baseline, reference_feet, feet_mm, row):
    ref = arm_rel(actual)-arm_rel(baseline)
    pred = arm_rel(joints)-arm_rel(baseline)
    arm_size = np.linalg.norm(pred,axis=1)
    side = int(np.argmax(np.linalg.norm(ref,axis=1)))
    reach = row['action']!='base'
    wrist_mm = np.linalg.norm(joints[[20,21]]-actual[[20,21]],axis=1)*1000
    dot = float(np.dot(pred[side],ref[side])/
                max(np.linalg.norm(pred[side])*np.linalg.norm(ref[side]),1e-7))
    pitch = lambda j: np.degrees(np.arctan2((j[12]-j[0])[1],(j[12]-j[0])[2]))
    yaw = lambda j: np.degrees(np.arctan2((j[17]-j[16])[1],(j[17]-j[16])[0]))
    yaw_error = abs((float(yaw(joints)-yaw(actual))+180)%360-180)
    pitch_error = abs(float(pitch(joints)-pitch(actual)))
    pelvis_mm = float(np.linalg.norm(joints[0,:2]-actual[0,:2])*1000)
    lifted = int(np.argmax(reference_feet))
    obvious_lift = row['action']=='combined' and reference_feet[lifted]>=35.
    checks = {
        'pelvis':pelvis_mm<=90., 'trunk_pitch':pitch_error<=15., 'facing':yaw_error<=20.,
        'arm_direction': not reach or int(np.argmax(arm_size))==side and dot>=.5,
        'wrist':bool(wrist_mm[side]<=150.) if reach else bool(wrist_mm.max()<=150.),
        'major_lift':bool(not obvious_lift or feet_mm[lifted]-feet_mm[1-lifted]>=12.),
    }
    return dict(good=all(checks.values()),checks=checks,active_side=['left','right'][side] if reach else None,
                pelvis_mm=pelvis_mm,pitch_error_deg=pitch_error,yaw_error_deg=yaw_error,
                wrist_mm=wrist_mm.tolist(),mean_joint_mm=float(np.linalg.norm(joints[:22]-actual[:22],axis=1).mean()*1000),
                feet_mm=list(feet_mm))


def initialize():
    global runtime, model, normals, head
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    model,normals = feet.previous.load_model('conditioned')
    selection = read(MODEL/'results/selection.json')
    audit = read(MODEL/'results/entry_audit.json')
    assert audit['recommended']==selection['selected']=='control'
    assert audit['blind_sha256']==digest(MODEL/'results/blind.json')
    head = load_checkpoint(selection['variants'][audit['recommended']]['representative'])


def evaluate(job):
    row,asset,condition = job
    folder = folder_for(row,condition)
    registration = read(folder/'registration.json')
    records = feet.local_cameras(read(folder/'cameras.json'),registration['world_from_furniture'])
    sample = feet.inputs(runtime,model,normals,folder,records,asset)
    sample['asset'] = asset
    logit,raw,target = readings(head,sample)
    q,t,k = baseline_fit(runtime,sample,logit,raw)
    truth = [row['height_mm'][side] for side in ('left','right')]
    reference,neutral = joints_for(row['id']),joints_for(row['family']+'_base')
    _,initial = runtime.body(sample['q'],sample['t'],mesh=False)
    _,joints = runtime.body(q,t,mesh=False)
    heights = feet.previous.foot_heights(k['final']).tolist()
    initial_metrics = pose_measurement(initial.numpy(),reference,neutral,truth,sample['original'].tolist(),row)
    final = pose_measurement(joints.numpy(), reference,neutral,truth,heights,row)
    return dict(id=row['id'],action=row['action'],kind=asset['kind'],furniture=asset['id'],condition=condition,
                initial=initial_metrics,final=final,supported=k['seat_supported'],collision_free=k['collision_free'],
                seat_gap_mm=feet.previous.seat_gap(k['final']),route=k['used'],
                floor_penetration_mm=k['final']['ground_penetration_mm'],actual_joint_positions=reference[:22].tolist(),
                reconstructed_joints=joints[:22].tolist(),foot_network_height_mm=target.tolist(),
                pose=q.tolist(),translation=t.tolist(),
                success=final['good'] and k['collision_free'] and k['seat_supported'])


def summarize(rows):
    groups = {'base':('base',),**FACTORS}
    baseline = {x['id']:x for x in rows if x['condition']=='base'}
    output = {}
    for label, conditions in groups.items():
        selected = [x for x in rows if x['condition'] in conditions]
        accurate_before = {x['id'] for x in selected if baseline[x['id']]['initial']['good'] and not x['initial']['good']}
        failures = [dict(id=x['id'], condition=x['condition'],
                         failed=[k for k,passed in x['final']['checks'].items() if not passed],
                         collision=x['collision_free'],seat=x['supported'])
                    for x in selected if baseline[x['id']]['success'] and not x['success']]
        output[label] = dict(cases=len(selected),success=sum(x['success'] for x in selected),
            action=sum(x['final']['good'] for x in selected), physical=sum(x['collision_free'] and x['supported'] for x in selected),
            collision_free=sum(x['collision_free'] for x in selected), mean_joint_mm=float(np.mean([x['final']['mean_joint_mm'] for x in selected])),
            newly_wrong=failures, lost_initial_poses=sorted(accurate_before),
            pose_drift_from_base_mm=float(np.mean([np.linalg.norm(np.asarray(x['reconstructed_joints'])-
                np.asarray(baseline[x['id']]['reconstructed_joints']),axis=1).mean()*1000 for x in selected])))
    return output


if __name__=='__main__':
    manifest,assets,audit = verify()
    jobs = [(row,assets[row['furniture']],condition) for row in manifest for condition in STYLES]
    output = []
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for result in pool.map(evaluate,jobs,chunksize=1):
            output.append(result)
            if len(output)%14==0:
                print('reconstructed',len(output),'/',len(jobs),flush=True)
    results = summarize(output)
    write(HERE/'results/evaluation.json',dict(results=results,capture_audit=audit,cases=output,
        render_sha256=digest(HERE/'captures/manifest.json'),plan_sha256=digest(HERE/'plan.md')))
    print(results,flush=True)
