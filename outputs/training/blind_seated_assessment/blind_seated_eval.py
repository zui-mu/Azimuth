"""Seal and score complete and cropped three-view inputs on new seated poses."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from azimuth.body import JOINT_INDEX, load_pose
from azimuth.case import load_cameras, read_json
from azimuth.training.arm_pose_fusion import ARM_JOINT_NAMES, infer_landmarks
from azimuth.training.contact_optimization import CorrectedPose, IMAGE_SIZE, decode, runtime
from azimuth.training.hip_contact_corrector import HipContactCorrector
from azimuth.training.image_diagnostic import image_response, score_points
from azimuth.training.phase45_eval import mesh_metrics
from azimuth.training.pose_data import load_example
from azimuth.training.pose_train import EVAL_JOINTS, reconstruct_joints
from azimuth.training.train_views import atomic_json, save_estimate


CONDITIONS = ('full','crop')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def model_sources(project):
    outputs = project/'outputs/training'
    return {'locator':outputs/'upper_body_landmark_study/results/weights.pt',
            'baseline':outputs/'pose_mesh_contact_study/results/stage4/selected.pt',
            'corrector':outputs/'contact_preservation_study/results/hip_clearance/weights.pt',
            'body':project/'model/smplx/SMPLX_NEUTRAL.npz', 'chair':project/'model/chair.json',
            'chair_blend':project/'model/chair.blend'}


def audit_crop(directory):
    full = load_cameras(directory/'full')
    crop = load_cameras(directory/'crop')
    if [c.id for c in full] != [c.id for c in crop]:
        raise ValueError('Cameras must appear in the same order in both conditions')
    changed = []
    for a,b in zip(full,crop):
        pa = directory/'full/images'/f'{a.id}.png'
        pb = directory/'crop/images'/f'{a.id}.png'
        if not np.array_equal(a.R,b.R) or not np.array_equal(a.t,b.t):
            raise ValueError('A crop changed camera extrinsics')
        if (a.width,a.height) == (b.width,b.height):
            if not np.array_equal(a.K,b.K) or pa.read_bytes() != pb.read_bytes():
                raise ValueError('An unchanged view differs across conditions')
            continue
        corner = a.K[:2,2] - b.K[:2,2]
        x,y = np.rint(corner).astype(int)
        translated = np.array([[1,0,-x],[0,1,-y],[0,0,1.]]) @ a.K
        if (not np.allclose(translated,b.K,atol=1e-8,rtol=0) or x < 0 or y < 0
                or x+b.width > a.width or y+b.height > a.height):
            raise ValueError('Expected a pure pixel crop with translated principal point')
        with Image.open(pa) as src, Image.open(pb) as dest:
            if not np.array_equal(np.asarray(src.crop((x,y,x+b.width,y+b.height))),np.asarray(dest)):
                raise ValueError('The cropped PNG does not correspond to the calibrated rectangle')
        changed.append({'camera':a.id,'crop_rectangle_xyxy':[int(x),int(y),int(x+b.width),int(y+b.height)],
                        'original_dimensions':[a.width,a.height], 'crop_dimensions':[b.width,b.height]})
    if len(changed) != 1:
        raise ValueError('Expected exactly one cropped camera')
    return [c.id for c in full], changed[0]


def freeze(args):
    if (args.stage/'results').exists():
        raise FileExistsError('Seal reference and photo files before prediction')
    ids = read_json(args.stage/'pose_ids.json')
    if ids != [f'{family}_{i:02}' for family in ('ground','reach','raised') for i in range(1,5)]:
        raise ValueError('Expected the planned twelve poses')
    rows = []
    common = None
    for pose in ids:
        directory = args.stage/'cases'/pose
        cameras, crop = audit_crop(directory)
        calibration = read_json(directory/'full/cameras.json')
        if common is None:
            common = calibration
        if calibration != common:
            raise ValueError('Full views must use identical cameras for same-camera swaps')
        required = [directory/'reference'/name for name in ('pose.npz','mesh.npz','quality.json')]
        for condition in CONDITIONS:
            required.append(directory/condition/'cameras.json')
            required.extend(directory/condition/'images'/f'{c}.png' for c in cameras)
        rows.append({'id':pose, 'camera_ids':cameras,'crop':crop,
                     'input_hashes':{p.relative_to(args.stage).as_posix():sha(p) for p in required}})
    sources = model_sources(args.project)
    sealed = {'poses':rows,'model_sha256':{key:sha(value) for key,value in sources.items()},
              'scoring_script_sha256':sha(Path(__file__)),'demo_pose':'raised_01',
              'floor_threshold_mm':.1,'lifted_side_clearance_threshold_mm':5.,
              'scope':'new authored synthetic poses, fixed neutral body and chair, three new calibrated cameras'}
    path = args.stage/'sealed_manifest.json'
    if path.exists():
        raise FileExistsError('This blind study is already sealed')
    atomic_json(path,sealed)
    print('Sealed',len(rows),'novel poses and calibrated pairs',sha(path),flush=True)


@torch.no_grad()
def evaluate(args):
    frozen = read_json(args.stage/'sealed_manifest.json')
    if sha(Path(__file__)) != frozen['scoring_script_sha256']:
        raise ValueError('Scoring script changed after sealing')
    sources = model_sources(args.project)
    if {key:sha(value) for key,value in sources.items()} != frozen['model_sha256']:
        raise ValueError('Frozen checkpoint or scene provenance changed')
    for row in frozen['poses']:
        for file,digest in row['input_hashes'].items():
            if sha(args.stage/file) != digest:
                raise ValueError(f'Input changed after sealing: {file}')
    args.locator,args.baseline = sources['locator'],sources['baseline']
    body,chair,locator,base,stats,mesh,identity = runtime(args)
    correction = torch.load(sources['corrector'],weights_only=True,map_location='cpu')
    for name in ('baseline_sha256','locator_sha256','body_sha256','chair_sha256'):
        if correction['identity'][name] != identity[name]:
            raise ValueError(f'Incompatible contact correction: {name}')
    head = HipContactCorrector(mesh).eval()
    head.load_state_dict(correction['model_state'])
    models = {'base':base, 'contact':CorrectedPose(base,stats,mesh,head).eval()}
    ids = [row['id'] for row in frozen['poses']]
    cameras = [row['camera_ids'] for row in frozen['poses']]
    if not all(group == cameras[0] for group in cameras):
        raise ValueError('Expected shared camera IDs')
    cases = args.stage/'cases'
    output = args.stage/'results'
    output.mkdir(exist_ok=False)
    evidence = {}
    predictions = {}
    for condition in CONDITIONS:
        samples = [load_example(cases/pose/condition,image_size=IMAGE_SIZE) for pose in ids]
        frames = torch.stack([row['images'] for row in samples])
        camera_features = torch.stack([row['cameras'] for row in samples])
        xy,confidence = infer_landmarks(locator,frames)
        evidence[condition] = (xy,confidence,camera_features)
        for name,model in models.items():
            q,t = decode(model(xy,confidence,camera_features),stats)
            if not torch.isfinite(q).all() or not torch.isfinite(t).all():
                raise ValueError(f'Nonfinite prediction from {name} on {condition}')
            predictions[condition,name] = q,t
    # Reference coordinates enter scoring after both predictions for both conditions.
    refs = [load_pose(cases/pose/'reference/pose.npz') for pose in ids]
    ref_q,ref_t = (torch.from_numpy(np.stack(items)) for items in zip(*refs))
    ref_joints = reconstruct_joints(body,ref_q,ref_t)
    qualities = [read_json(cases/pose/'reference/quality.json') for pose in ids]
    arm_ids = [JOINT_INDEX[name] for name in ARM_JOINT_NAMES]
    summary, flat = {}, []
    for condition in CONDITIONS:
        summary[condition] = {}
        for name,model in models.items():
            q,t = predictions[condition,name]
            pose_joints = reconstruct_joints(body,q,t)
            joint_errors = (pose_joints-ref_joints).norm(dim=-1)*1000.
            geometry = mesh_metrics(body,chair,q,t,ref_q,ref_t,ids,[cameras[0]])
            rows = []
            for index,(pose,data,quality) in enumerate(zip(ids,geometry['cases'],qualities)):
                score = data['predicted_mesh']
                lifted_side = quality['raised_side']
                predicted_lift = min(score['feet_gap_mm'][lifted_side].values()) if lifted_side else None
                true_lift = quality['reference_lift_min_mm']
                row = {'id':pose,'family':quality['family'],'condition':condition,'model':name,
                       'joint_mm':joint_errors[index,EVAL_JOINTS].mean().item(),
                       'arm_joints_mm':joint_errors[index,arm_ids].mean().item(),
                       'mesh_mm':data['mesh_mpvpe_mm'],'chair_intersection':data['chair_intersection'],
                       'ground_depth_mm':score['ground_penetration_mm'],
                       'seat_gap_mae_mm':data['contact']['seat']['gap_mae_observed_mm'],
                       'foot_gap_mae_mm':data['contact']['feet']['gap_mae_observed_mm'],
                       'reference_raised_side':lifted_side,'reference_lift_mm':true_lift,
                       'predicted_lift_mm':predicted_lift,
                       'absolute_lift_error_mm':abs(predicted_lift-true_lift) if lifted_side else None,
                       'lifted_foot_put_on_floor':predicted_lift<=5. if lifted_side else None}
                rows.append(row); flat.append(row)
                where = output/'predictions'/pose/condition/name
                save_estimate(where,body,chair,q[index],t[index],ref_q[index],ref_t[index])
            result = {'geometry':geometry['summary'],'cases':rows,
                      'by_family':{group:summarize([row for row in rows if row['family']==group])
                                   for group in ('ground','reach','raised')},'aggregate':summarize(rows)}
            if condition == 'full':
                locations,confidence,calibration = evidence[condition]
                donors = list(range(1,len(ids))) + [0]
                if not torch.equal(calibration,calibration[0].expand_as(calibration)):
                    raise ValueError('Cannot swap photos between differing calibrations')
                swapped = reconstruct_joints(body,*decode(model(locations[donors],confidence[donors],calibration),stats))
                mean_q,mean_t = decode(torch.zeros((len(ids),69)),stats)
                mean = reconstruct_joints(body,mean_q,mean_t)
                absent = reconstruct_joints(body,*decode(model(torch.full_like(locations,.5),
                                            torch.zeros_like(confidence),calibration),stats))
                response = image_response(pose_joints[:,EVAL_JOINTS],swapped[:,EVAL_JOINTS],
                                          absent[:,EVAL_JOINTS],ref_joints[:,EVAL_JOINTS],donors)
                response['training_mean_pose'] = score_points(mean[:,EVAL_JOINTS],ref_joints[:,EVAL_JOINTS])
                result['swap'] = response
            else:
                original = summary['full'][name]['cases']
                result['paired_crop'] = {'joint_delta_mm': float(np.mean([a['joint_mm']-b['joint_mm'] for a,b in zip(rows,original)])),
                                         'arm_delta_mm':float(np.mean([a['arm_joints_mm']-b['arm_joints_mm'] for a,b in zip(rows,original)])),
                                         'joint_worsened_count':sum(a['joint_mm']>b['joint_mm'] for a,b in zip(rows,original))}
            summary[condition][name] = result
        before,after = (predictions[condition,key] for key in models)
        arm_shift = (reconstruct_joints(body,*after)[:,arm_ids]-reconstruct_joints(body,*before)[:,arm_ids]).abs().max().item()
        summary[condition]['max_contact_arm_coordinate_shift_mm'] = arm_shift * 1000.
        print(condition,{name:summary[condition][name]['aggregate'] for name in models},flush=True)
    target = output/'per_case.csv'
    with target.open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    atomic_json(output/'evaluation.json',{'complete':True,'manifest_sha256':sha(args.stage/'sealed_manifest.json'),
                 'model_sha256':frozen['model_sha256'],'conditions':summary,'demo_pose':frozen['demo_pose']})


def summarize(rows):
    lifted = [row for row in rows if row['reference_lift_mm'] is not None]
    return {'count':len(rows),'joint_mm':float(np.mean([row['joint_mm'] for row in rows])),
            'arm_joints_mm':float(np.mean([row['arm_joints_mm'] for row in rows])),
            'mesh_mm':float(np.mean([row['mesh_mm'] for row in rows])),
            'chair_intersection_cases':sum(row['chair_intersection'] for row in rows),
            'floor_cases_over_point_one_mm':sum(row['ground_depth_mm']>.1 for row in rows),
            'max_ground_depth_mm':max(row['ground_depth_mm'] for row in rows),
            'raised_count':len(lifted),'raised_foot_put_on_floor_count':sum(row['lifted_foot_put_on_floor'] for row in lifted),
            'mean_raised_clearance_mm':float(np.mean([row['predicted_lift_mm'] for row in lifted])) if lifted else None,
            'mean_raised_error_mm':float(np.mean([row['absolute_lift_error_mm'] for row in lifted])) if lifted else None}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','evaluate'))
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--stage',type=Path,required=True)
    args=parser.parse_args()
    {'freeze':freeze,'evaluate':evaluate}[args.mode](args)
