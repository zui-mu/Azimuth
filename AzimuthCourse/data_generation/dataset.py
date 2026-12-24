"""Explicit course9d_v1 adapter. No hidden split aliases or training entry changes."""
from .generate import R,D,T,read,sha,a,np
from azimuth.prediction.unified._core.contact_data import read_triplet,load_inputs
from azimuth.prediction.unified._core.triangulation import group,local_cameras
from azimuth.prediction.unified._core.frontend_quality import POINT_NAMES,quality_of
from azimuth.solver.refiner.visual_fidelity import _foot_stations
from training.datasets.target_decoder_dataset import load_reference_pose,_pose_signature
from training.datasets.local_correction_dataset import source_geometry,reference_geometry

def open_split(split):
    if split not in ('train','development'):
        raise PermissionError('course9d_v1 public splits only')
    p=D/'manifests'/('combined_'+split+'_v2.json')
    assert sha(p)==read(D/'split_isolation.json')['manifest_hashes'][p.name]
    rows=read(p)['rows']
    for x in rows:
        if x['split']!=split or x['access_role']!=split or x['version']!='course9d_v1':
            raise ValueError('split or version mismatch')
    return rows

def features(x):
    if x['access_role'] not in ('train','development'):
        raise PermissionError('sealed')
    views=R/x['views']
    path=R/x['observation']
    assert sha(path)==x['observation_sha256']
    data=read(path)
    assert data['images']==x['image_sha256'] and sha(views/'cameras.json')==data['cameras_sha256']==x['cameras_sha256']
    assert sha(R/x['furniture'])==x['cad_sha256'] and sha(views/'registration.json')==x['registration_sha256']
    trip=read_triplet(views,R/x['furniture'],x['camera_ids'])
    assert np.array_equal(trip.world,np.eye(4)) and all(sha(views/f)==v for f,v in data['images'].items())
    images,cal=load_inputs(trip)
    obs=data['observations']
    cams=local_cameras(trip.records,{'world_from_furniture':trip.world})
    assert [v['camera_id'] for v in obs]==list(trip.camera_ids)
    fused=group(cams,obs,POINT_NAMES)
    local=dict(id=x['sample_id'],anchor=x['views'],bank=trip.bank,camera_ids=list(trip.camera_ids),
        camera_centers_furniture_m={c['id']:(-np.asarray(c['R']).T@c['t']).tolist() for c in trip.records},
        point_names=list(POINT_NAMES),points_m=[pt if ok else [0.]*3 for pt,ok in zip(fused['xyz_m'],fused['valid'])],
        quality=[quality_of(fused['points'][n],obs,n) for n in POINT_NAMES],
        fused_diagnostics={n:{k:v for k,v in d.items() if k!='candidates'} for n,d in fused['points'].items()},
        floor_z_m=trip.asset['floor_z'],seat_z_m=trip.asset['seat_contact']['z'])
    assert np.isfinite(source_geometry(local)['features']).all()
    return local,images,cal,trip.asset,data['visual_context']

def targets(x,body,palms):
    if x['access_role'] not in ('train','development'):
        raise PermissionError('sealed')
    assert sha(R/x['mesh'])==x['mesh_sha256'] and _pose_signature(R/x['pose'])==x['pose_sha256']
    q,t=load_reference_pose(R/x['pose'])
    with np.load(R/x['mesh']) as m:
        v,j=m['vertices'],m['joints_m']
    feet=_foot_stations(v,body.template)
    hand=[]
    normals=[]
    for i,s in enumerate(a.SIDES):
        h,r,u=[v[palms[s][k]].mean(0) for k in ('heel','radial','ulnar')]
        normal=(2*i-1)*np.cross(r-h,u-h)
        normals.append(normal/np.linalg.norm(normal))
        hand.append([j[20+i],h,r,u])
    labels=dict(foot_gt_m=[feet[s,k] for s in a.SIDES for k in ('heel','forefoot')],
                hand_gt_m=hand,palm_normal_gt=normals,pelvis_gt_m=j[0],lift_side=x['lift_side'],
                rail_contact=x['rail_contact'],thigh_contact=x['thigh_contact'])
    assert all(np.isfinite(z).all() for z in reference_geometry(labels).values())
    return labels,q,t
