"""Registered box-part furniture bundles for the seated interaction pilot."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SIZES = {
    'bench_train_low': ('train','bench',.405, .94,.40),
    'bench_train_high': ('train','bench',.459,1.10,.46),
    'bed_train_low': ('train','bed',.425,1.00,1.60),
    'bed_train_high': ('train','bed',.451,1.26,1.78),
    'bench_val': ('val','bench',.448,.99,.43),
    'bed_val': ('val','bed',.444,1.16,1.69),
    'bench_test': ('test','bench',.433,1.21,.47),
    'bed_test': ('test','bed',.465,1.10,1.87),
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def definition(name):
    split, kind, height, width, depth = SIZES[name]
    half = width/2.
    front = .207 if kind=='bench' else .159
    back = front-depth
    boxes = []

    def part(label, low, high, material):
        boxes.append(dict(name=label,min=low,max=high,material=material))

    if kind == 'bench':
        part('seat',[-half,back,-.041],[half,front,0.],'wood')
        for side,x in (('left',-half+.11),('right',half-.11)):
            for end,y in (('rear',back+.065),('front',front-.070)):
                part(f'{side}_{end}_leg',[x-.022,y-.022,-height],[x+.022,y+.022,-.041],'frame')
        part('rear_brace',[-half+.11,back+.08,-.18],[half-.11,back+.115,-.132],'frame')
    else:
        part('seat',[-half,back,-.111],[half,front,0.],'mattress')
        part('platform',[-half+.025,back+.025,-.16],[half-.025,front-.035,-.111],'frame')
        for side,x in (('left',-half+.115),('right',half-.115)):
            for end,y in (('rear',back+.16),('front',front-.13)):
                part(f'{side}_{end}_leg',[x-.031,y-.031,-height],[x+.031,y+.031,-.16],'frame')
    return dict(id=name,split=split,kind=kind,units='m',floor_z=-height,
        seat_contact=dict(x=[-half,half],y=[back,front],z=0.),collision_boxes=boxes,
        mesh='furniture.obj')


def geometry(folder):
    value = read(folder/'furniture.json')
    mesh_path = folder/value['mesh']
    if value['units']!='m' or mesh_path.parent!=folder or mesh_path.suffix.lower()!='.obj' or not mesh_path.is_file():
        raise ValueError('Expected a registered metre-scale furniture mesh')
    vertices,faces = parts_mesh(value['collision_boxes'])
    observed_vertices,observed_faces = [],[]
    for line in mesh_path.read_text(encoding='ascii').splitlines():
        tokens = line.split()
        if tokens and tokens[0]=='v':
            observed_vertices.append([float(x) for x in tokens[1:]])
        if tokens and tokens[0]=='f':
            observed_faces.append(tuple(int(x)-1 for x in tokens[1:]))
    if (len(observed_vertices)!=len(vertices) or not np.allclose(observed_vertices,vertices,rtol=0.,atol=1e-8)
            or observed_faces!=faces):
        raise ValueError('Furniture mesh must match its registered rigid parts')
    return value


def chair():
    return dict(**read(PROJECT/'model/chair.json'),id='chair_original',kind='chair')


def parts_mesh(boxes):
    vertices, faces = [], []
    for box in boxes:
        x,y,z = box['min']
        X,Y,Z = box['max']
        start = len(vertices)
        vertices.extend(((x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)))
        sides = ((3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))
        faces.extend(tuple(start+j for j in side) for side in sides)
    return vertices,faces


def save_asset(name):
    asset = definition(name)
    folder = HERE/'furniture'/name
    write(folder/'furniture.json',asset)
    vertices,faces = parts_mesh(asset['collision_boxes'])
    obj = [f'o {name}']
    obj.extend('v '+' '.join(f'{number:.9f}' for number in vert) for vert in vertices)
    obj.extend('f '+' '.join(str(index+1) for index in face) for face in faces)
    (folder/asset['mesh']).write_text('\n'.join(obj)+'\n',encoding='ascii')


def features(asset):
    support = asset['seat_contact']
    width = support['x'][1]-support['x'][0]
    depth = support['y'][1]-support['y'][0]
    seat = next(box for box in asset['collision_boxes'] if box['name']=='seat')
    return np.asarray([(support['z']-asset['floor_z']-.45)/.10,
        (width-.46)/.70,(depth-.44)/1.45,(support['y'][1]-.22)/.10,
        (seat['max'][2]-seat['min'][2]-.028)/.09,
        float(any(box['name']=='backrest' for box in asset['collision_boxes']))],dtype=np.float32)


def local_cameras(records, transform):
    matrix = np.asarray(transform,dtype=float)
    valid_shape = matrix.shape==(4,4) and np.isfinite(matrix).all()
    if not valid_shape or not np.allclose(matrix[3],[0.,0.,0.,1.]):
        raise ValueError('Expected a finite homogeneous world-from-furniture transform')
    rotation = matrix[:3,:3]
    if (not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(rotation),1.,atol=1e-5)
            or not np.allclose(rotation[:,2],[0.,0.,1.],atol=1e-5)):
        raise ValueError('Furniture pose must preserve gravity and scale')
    result = []
    for camera in records:
        world_r = np.asarray(camera['R'])
        t = world_r @ matrix[:3,3] + np.asarray(camera['t'])
        result.append(dict(camera,R=(world_r@rotation).tolist(),t=t.tolist()))
    return result
