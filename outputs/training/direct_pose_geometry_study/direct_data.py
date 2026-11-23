"""Load existing train/validation inputs and reserved three-camera blind inputs."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import torch

from direct_model import HERE, SCENE, BASE, digest, feet, read
from azimuth.body import load_pose

ARCHIVE = HERE.with_name('multifurniture_study')
NATIVE = HERE.with_name('foot_contact_study')
WALL = SCENE/'wall_training'
TRIPLES = tuple(views for views in combinations(range(6),3) if views[-1]-views[0]>=3)
PILOT_PAIR = ((0,2,4),(1,3,5))
PILOT_TEST = (0,3,5)
PILOT_IDS = (
    'bench_train_low_01_base','bench_train_low_01_reach','bench_train_low_02_reach',
    'bench_train_high_02_reach','bed_train_low_01_combined','bed_train_high_02_combined',
)


def folders(row, split, wall_ids):
    if split=='blind':
        return {look:HERE/'captures'/look/'cases'/row['id']/'views' for look in ('plain','varied')}
    photos = {look:NATIVE/'captures'/look/'cases'/row['id']/'views' for look in ('plain','varied')}
    if row['id'] in wall_ids:
        photos.update({look:WALL/'captures'/look/row['id']/'views' for look in ('wall_1','wall_2')})
    return photos


def reference(root, name):
    return root/'references/cases'/name/'reference'


def labels(root,row):
    path = reference(root,row['id'])
    for name,stamp in row['reference_sha256'].items():
        assert digest(path/name)==stamp, path/name
    q,t=load_pose(path/'pose.npz')
    with np.load(path/'mesh.npz',allow_pickle=False) as mesh:
        values=(mesh['joints_m'].copy(),mesh['vertices'].copy())
    return q,t,*values


@torch.no_grad()
def capture(runtime, split):
    folder = HERE if split=='blind' else ARCHIVE
    manifest = folder/'references'/f'{split}.json'
    rows = read(manifest)['examples']
    assert len(rows)=={'train':80,'val':20,'blind':24}[split]
    assets = {name:feet.geometry(folder/'furniture'/name) for name in sorted({r['furniture'] for r in rows})}
    widgets = {name:runtime.constraints(asset) for name,asset in assets.items()}
    first = next(iter(widgets.values())).vertex_indices
    assert all(torch.equal(x.vertex_indices,first) for x in widgets.values())
    receipt = {str(manifest):digest(manifest)}
    wall_ids = set()
    picture_hashes = {}
    if split=='blind':
        log = read(HERE/'captures/blind.json')
        assert log['manifest']==digest(manifest) and len(log['images'])==144 and log['projection_max_px']<.01
        picture_hashes={HERE/path: h for path,h in log['images'].items()}
    else:
        old = read(NATIVE/'captures'/f'{split}.json')
        assert old['manifest']==digest(manifest)
        picture_hashes={NATIVE/path:h for path,h in old['images'].items()}
        wall = read(WALL/f'{split}.json')
        wall_ids={r['id'] for r in wall['rows']}
        picture_hashes.update({WALL/path:h for path,h in wall['images'].items()})
    items, tokens, poses, translations, joints, surfaces, groups = [],[],[],[],[],[],[]
    for row in rows:
        q,t,j,v = labels(folder,row)
        ref = reference(folder,row['id'])
        receipt.update({str(ref/name):stamp for name,stamp in row['reference_sha256'].items()})
        for look,path in folders(row,split,wall_ids).items():
            registration=read(path/'registration.json')
            assert registration['furniture']==row['furniture']
            records=sorted(read(path/'cameras.json'),key=lambda x:x['id'])
            assert len(records)==(6 if split=='train' else 3)
            for r in records:
                photo = path/r['image']
                stamp=digest(photo)
                assert stamp==picture_hashes[photo],photo
                receipt[str(photo)]=stamp
            for name in ('registration.json','cameras.json'):
                receipt[str(path/name)]=digest(path/name)
            cameras=feet.local_cameras(records,registration['world_from_furniture'])
            # The held-out path extracts precisely the three views used by inference.
            tokens.append(runtime.tokens(path,cameras,assets[row['furniture']]))
            items.append(dict(row=row,look=look,folder=path,records=cameras))
            poses.append(q)
            translations.append(t)
            joints.append(j)
            surfaces.append(v[first])
            groups.append(list(widgets).index(row['furniture']))
    for name,asset in assets.items():
        for file in ('furniture.json',asset['mesh']):
            file_path=folder/'furniture'/name/file
            receipt[str(file_path)]=digest(file_path)
    as_tensor=lambda x:torch.tensor(np.asarray(x),dtype=torch.float32)
    return SimpleNamespace(items=items,tokens=torch.stack(tokens),q=as_tensor(poses),t=as_tensor(translations),
                           joints=as_tensor(joints),surfaces=as_tensor(surfaces),groups=torch.tensor(groups),
                           widgets=list(widgets.values()),assets=assets,receipt=receipt)
