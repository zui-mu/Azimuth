"""Course-9D public rows plus hash-bound Course-8 rehearsal."""
from collections import defaultdict,Counter
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from .local_correction_dataset import load_rows, receipts, validate_split_identity, batch_with_targets

def load_transfer(root, data, init):
    manifest=data/'manifests'
    hashes=json.loads((data/'handoff.json').read_bytes())['files']
    def load(name):
        file=manifest/(name+'.json')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==hashes['manifests/'+file.name]
        return file
    legacy=Path(init['train_receipts'][0]['path']).parent
    assert receipts(legacy)==init['train_receipts']
    old=load_rows(legacy,data_root=root)
    train,dev=[load_rows(load('local_'+s)) for s in ('train','development')]
    assert (len(old),len(train),len(dev))==(531,180,108)
    streams=[]
    for split,rows in zip(('train','development'),(train,dev)):
        records=json.loads(load('combined_'+split+'_v2').read_bytes())['rows']
        for x,r in zip(records,rows,strict=True):
            assert x['split']==x['access_role']==split and x['pose_sha256']==r['numeric_pose_sha256']
            assert x['sample_id']==r['id'] and x['family_id']==r['family']
            assert x['views']==r['anchor'] and sorted(x['image_sha256'].values())==sorted(i['sha256'] for i in r['images'])
            for key,h in [('observation','observation_sha256'),('mesh','mesh_sha256'),('pose','pose_file_sha256'),('furniture','cad_sha256')]:
                assert hashlib.sha256((root/x[key]).read_bytes()).hexdigest()==x[h]
            r['source']=x['source_identity']
            r['active']=x['hand_side']
        streams.append(records)
    audit=validate_split_identity(old+train,dev)
    orig=[r for r in json.loads(load('inventory_development').read_bytes())['rows'] if r['source_identity']=='original']
    audit['original']=validate_split_identity(old+train,[dict(family=x['family_id'],numeric_pose_sha256=x['pose_sha256'],anchor=x['views'],pose_anchor=x['parent_id'],images=[dict(sha256=v) for v in x['image_sha256'].values()]) for x in orig])
    packs=[batch_with_targets(rows,init['constants'],mode='world_constant') for rows in (old,train,dev)]
    def keys(batch):
        return {hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in batch['x']}
    assert not ((keys(packs[0])|keys(packs[1]))&keys(packs[2]))
    audit['feature_overlap']=0
    for b in packs:
        assert torch.isfinite(b['x']).all()
    return (old,train,dev),packs,audit

def pairs(rows):
    d=defaultdict(list)
    for i,x in enumerate(rows):
        d[x['numeric_pose_sha256']].append(i)
    assert all(len(v)==2 for v in d.values())
    return list(d.values())

def indices(rows,step,seed):
    old,train,_=rows
    rng=np.random.default_rng([seed,step])
    grouped=pairs(train)
    batch=[]
    for side in ('left','right'):
        choices=[v for v in grouped if train[v[0]]['active']==side]
        for idx in rng.choice(len(choices),4,replace=False):
            batch.extend(choices[idx])
    return batch,rng.choice(len(old),16,replace=False).tolist()
