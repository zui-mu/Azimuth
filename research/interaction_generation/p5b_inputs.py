"""Bind local P5B RGB, camera and original CAD with separate scoring references."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .batch_conditions import _camera, _raster, _rgb
from .body import load_shape_pose
from .boundary_funnel import BoundarySpec
from .camera_registration_observations import render_observation
from .geometry import OriginalMesh
from .node_b import read_triangular_obj
from .p0_benchmark import EXP1, EXP2, Inputs, _historical_cases
from .p4_stage2_pilot import AUDIT


P1 = AUDIT/'p1-camera-cad-reg-20261129T033816Z'/'paired-replay'/'cases'
P2A = AUDIT/'p2a-wholebody-orientation-20261129T045400Z'/'detector-cache'
TASK3 = AUDIT/'interaction-task3-round1-20261127T160852-0600'/'six-inputs'
P5 = AUDIT/'p5-funnel-dual-eval-pilot-20261130T223000Z'/'cases'
SYNTHETIC = (('sit_neutral', 'seated', 'seat'), ('sit_shaped', 'seated', 'seat'),
             ('table_bilateral_palms_neutral', 'standing_brace', 'table_top'),
             ('squat_neutral', 'squat', 'bench_top'))
SHORT_BETAS = (-1.5, 0., 0., 0., 0., 0., 0., 0., 0., 0.)
TALL_BETAS = (1.5, -1., .5, 0., 0., 0., 0., 0., 0., 0.)
NEUTRAL = (0.,)*10


@dataclass(frozen=True)
class Scene:
    id: str
    cohort: str
    spec: BoundarySpec
    region: str
    cad: OriginalMesh
    cameras: tuple
    images: tuple[Path, ...]
    masks: tuple | None
    detections: dict | None
    score_edges: tuple
    reference: tuple | None
    targets: tuple
    legacy_asset: Path | None = None


def _rgb_paths(inputs, rows, paths, hashes=None):
    if hashes is None:
        hashes = [None]*len(rows)
    return tuple(inputs.bind(p, digest) for p, digest in zip(paths, hashes, strict=True))


def _raw(record):
    return None if record is None else tuple(np.asarray(record[k]) for k in ('xy', 'scores', 'box'))


def _mask(inputs, path, expected):
    with np.load(inputs.bind(path, expected), allow_pickle=False) as arrays:
        return arrays['visible'].astype(bool), arrays['occluded'].astype(bool)


def _bind_gate_mask(inputs, folder, camera, rgb, registration):
    name = f"{camera['id']}-masks.npz"
    if (registration['view'] != camera['id'] or registration['observation'] != name or
            Path(registration['rgb']).resolve() != rgb or
            any(camera[k] != registration['initial'][k] for k in ('width', 'height', 'K', 'R', 't'))):
        raise ValueError(f"{camera['id']}: cached mask belongs to a different capture or camera")
    return _mask(inputs, folder/name, registration['observation_sha256'])


def _support(part, surface, role='support'):
    return dict(part=part, surface=surface, state='contact', load=role, visibility='visible')


def _synthetic(inputs):
    corpus = inputs.read(EXP2/'corpus.json')
    cases = {entry['id']: entry for entry in corpus['cases']}
    frames = {r['case_id']: r for r in inputs.read(EXP2/'dataset/manifest.json')['rows'] if r['tier']==0}
    cache = inputs.read(P2A/'manifest.json')
    detector = {(r['case_id'],r['tier']): r for r in cache['rows']}
    for key, kind, region in SYNTHETIC:
        entry, frame = cases[key], frames[key]
        rgb = _rgb_paths(inputs, frame['cameras_input'], frame['rgb_files'], frame['rgb_sha256'])
        cameras = tuple(frame['cameras_input'])
        folder = P1/key/'tier0'
        registrations = inputs.read(folder/'registration.json')
        masks = tuple(_bind_gate_mask(inputs, folder, c, path, reg)
                      for c, path, reg in zip(cameras, rgb, registrations, strict=True))
        binding = detector[key, 0]
        cache_path = P2A/f'{key}__tier0.json'
        if binding['observation'] != cache_path.name:
            raise ValueError(f'{key}: DWPose cache file does not match its manifest entry')
        receipt = inputs.read(cache_path, binding['observation_sha256'])
        if receipt['case_id'] != key or set(receipt['views']) != {c['id'] for c in cameras}:
            raise ValueError(f'{key}: malformed DWPose cache')
        if receipt['rgb_sha256'] != frame['rgb_sha256']:
            raise ValueError(f'{key}: RGB identity differs from the DWPose cache')
        poses = {name: _raw(row) for name, row in receipt['views'].items()}
        regions = entry['regions']
        cad = OriginalMesh(*read_triangular_obj(inputs.bind(entry['cad_obj'], entry['cad_sha256'])), regions)
        if cad.sha256 != entry['cad_array_sha256']:
            raise ValueError(f'{key}: CAD array identity changed')
        reference = load_shape_pose(inputs.bind(entry['reference_pose'], entry['reference_sha256']))
        expected = tuple(_support(e['body_part'], e['surface'], e['role']) for e in entry['contacts'])
        yield Scene(key, 'synthetic', BoundarySpec(kind), region, cad, cameras, rgb, masks, poses,
                    expected, reference, (('neutral', NEUTRAL), ('short' if kind=='seated' else 'tall',
                                                 SHORT_BETAS if kind=='seated' else TALL_BETAS)))


def _historical(inputs):
    sources = inputs.read(EXP1/'matrix/sources.json')['cases']
    for key, case in _historical_cases(inputs):
        source = sources[key]
        rgb = _rgb_paths(inputs, source['camera_order'], case['images'], case['rgb_sha256'])
        cameras = []
        for view in source['camera_order']:
            values = source['cameras'][view]
            size = values['image_size'] if 'image_size' in values else (values['width'], values['height'])
            cameras.append(dict(values, id=view, width=size[0], height=size[1]))
        cad = OriginalMesh(*read_triangular_obj(inputs.bind(case['cad_obj'], case['cad_sha256'])), case['regions'])
        if cad.sha256 != case['cad_array_sha256']:
            raise ValueError(f'{key}: CAD array identity changed')
        target = ('tall', TALL_BETAS) if key == 'test_high' else ('short', SHORT_BETAS)
        yield Scene(key, 'historical', BoundarySpec('seated'), 'seat', cad, tuple(cameras), rgb, None, None,
                    tuple(case['evaluation_edges']), None, (('neutral', NEUTRAL), target),
                    inputs.bind(case['cad_source_metadata'], case['cad_source_metadata_sha256']))


def _replay_armrest(inputs, body):
    from .boundary_funnel import decode

    base = inputs.read(TASK3/'s2_box_armchair_hand_02_near_hover.json')
    dataset = Path(base['camera_source']).parents[3]
    key = 's2_box_armchair_hand_02_hand_contact'
    views = dataset/'captures'/key/'views'
    files = ('multifurniture_train_01', 'multifurniture_train_03', 'multifurniture_train_06')
    original = {c['id']:c for c in inputs.read(views/'cameras.json')}
    shift = np.asarray(base['rebase_translation_xyz_m'])
    cameras = tuple(dict(original[k], t=(np.asarray(original[k]['t'])-np.asarray(original[k]['R'])@shift).tolist())
                    for k in files)
    rgb = _rgb_paths(inputs, cameras, (views/c['image'] for c in cameras))
    ref = dataset/'references'/'s2_box_armchair_hand_02'/key
    q, t, betas = load_shape_pose(inputs.bind(ref/'pose.npz'))
    t = np.asarray(t+body.model_to_chair.numpy().T@shift, dtype=np.float32)
    v, _ = decode(body, q, t)
    cad = OriginalMesh(*read_triangular_obj(inputs.bind(base['cad'], base['cad_sha256'])), base['regions'])
    masks = []
    for camera in cameras:
        rendered = render_observation(cad.vertices, cad.faces, v, body.faces, camera)
        masks.append((rendered['visible'], rendered['occluded']))
    contact = _support('right_palm', 'right_armrest', 'touch')
    return Scene('armrest_hand_contact', 'synthetic', BoundarySpec('seated'), 'seat', cad, cameras, rgb,
                 tuple(masks), None, (_support('pelvis','seat'),_support('left_sole','ground'),
                                     _support('right_sole','ground'),contact), (q,t,betas),
                 (('neutral', NEUTRAL), ('short', SHORT_BETAS)), inputs.bind(base['cad_source_metadata']))


def _under(inputs, body, output):
    from .boundary_funnel import decode

    with np.load(inputs.bind(P5/'under_table_squat-cad.npz'), allow_pickle=False) as arrays:
        v, f = arrays['vertices'], arrays['faces']
    top = np.flatnonzero(np.all(abs(v[f,2]-v[:,2].max()) < 1.e-7, axis=1))
    cad = OriginalMesh(v, f, {'top':top})
    q, t, betas = load_shape_pose(inputs.bind(P5/'under_table_squat-final.npz'))
    person, _ = decode(body,q,t)
    output.mkdir()
    views = _camera(np.vstack((v,person)), np.array(((0.,1.,.05),(-.55,1.,.10),(.70,1.,.08))),
                    (720,540), 52., .07)
    cameras, images, masks = [], [], []
    for key, data in zip(('main','left','right'), views, strict=True):
        k,r,tr,*_ = data
        camera = dict(id=key,K=k.tolist(),R=r.tolist(),t=tr.tolist(),width=720,height=540)
        cf, cz, cm = _raster(v,f,(720,540),data)
        pf, pz, pm = _raster(person,body.faces,(720,540),data)
        occupied = pm & (~cm | (pz<cz))
        cad_color = _rgb(v,f,cf,cm)
        skin = _rgb(person,body.faces,pf,pm)
        # Convert the software renderer's blue default to a warm human silhouette.
        skin = np.clip(skin.astype(float)*[1.22,.91,.70]+[13.,9.,7.],0,255).astype(np.uint8)
        cad_color[occupied] = skin[occupied]
        path = output/f'{key}.png'
        Image.fromarray(cad_color).save(path)
        cameras.append(camera)
        images.append(path.resolve())
        masks.append((cm & ~occupied, occupied))
    return Scene('under_table_squat','synthetic',BoundarySpec('under','top'),'top',cad,tuple(cameras),
                 tuple(images),tuple(masks),None,(_support('left_sole','ground'),_support('right_sole','ground')),
                 (q,t,betas),(('neutral',NEUTRAL),('tall',TALL_BETAS)))


def load_scenes(inputs: Inputs, body, output):
    return (*_historical(inputs), *_synthetic(inputs), _replay_armrest(inputs, body),
            _under(inputs, body, output/'generated-under-table-rgb'))


def image_observation(rgb, detection):
    """Experimental colour/foreground evidence independent of the CAD projection."""
    h,w=rgb.shape[:2]
    if detection is None:
        return np.zeros((h,w),bool), np.zeros((h,w),bool)
    points,scores,box = detection
    x0,y0,x1,y1 = np.rint(box).astype(int)
    x0,y0,x1,y1 = max(1,x0-4), max(1,y0-4), min(w-2,x1+4), min(h-2,y1+4)
    if x1<=x0 or y1<=y0:
        return np.zeros((h,w),bool), np.zeros((h,w),bool)
    mask=np.zeros((h,w),np.uint8)
    mask[y0:y1,x0:x1]=cv2.GC_PR_FGD
    thick=max(3,round((y1-y0)*.030))
    for a,b in ((5,6),(5,11),(6,12),(11,12),(5,7),(7,9),(6,8),(8,10),
                (11,13),(13,15),(12,14),(14,16)):
        if min(scores[a],scores[b])>=.40:
            cv2.line(mask,tuple(np.rint(points[a]).astype(int)),tuple(np.rint(points[b]).astype(int)),
                     cv2.GC_FGD,thick)
    cv2.grabCut(rgb,mask,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    person=(mask & 1)>0
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    wood = (r-g>=4)&(r-g<=35)&(g-b>=5)&(g-b<=34)&(r>=72)&(r-b>=12)
    prefix=np.zeros_like(person)
    pad=(x1-x0)//2
    prefix[y0+(y1-y0)//4:min(h,y1+pad),max(0,x0-pad):min(w,x1+pad)]=True
    wood &= prefix & ~person
    total, labels, stats, _ = cv2.connectedComponentsWithStats(wood.astype(np.uint8))
    keep = np.flatnonzero(stats[1:total,cv2.CC_STAT_AREA]>=12)+1
    return np.isin(labels,keep), person
