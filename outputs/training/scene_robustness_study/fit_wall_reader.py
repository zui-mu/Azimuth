"""Train only the upper-body keypoint decoder on verified matched wall appearances."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from assess_conditions import HERE, REFERENCES, digest, feet, read, write

ROOT = HERE/'wall_training'
SOURCE = HERE.with_name('multifurniture_study')
LOOKS = ('base','wall_1','wall_2')
SEEDS = (34171,34172,34173)
STEPS = 200
BASE = feet.base.shared


def path_for(row,look):
    if look=='base':
        return REFERENCES/'captures/plain/cases'/row['id']/'views'
    return ROOT/'captures'/look/row['id']/'views'


def manifest(split):
    d = read(ROOT/f'{split}.json')
    assert len(d['rows'])=={'train':24,'val':12,'test':18}[split]
    assert len(d['images'])==len(d['rows'])*2*(6 if split=='train' else 3)
    assert all(digest(ROOT/key)==stamp for key,stamp in d['images'].items())
    file = SOURCE/'references'/f'{split}.json'
    upstream = {row['id']:row for row in read(file)['examples']}
    assert all(row==upstream[row['id']] for row in d['rows'])
    return d


def joints(row):
    source = SOURCE/'references/cases'/row/'reference/mesh.npz'
    with np.load(source,allow_pickle=False) as file:
        return file['joints_m']


@torch.no_grad()
def feats(locator, split):
    d = manifest(split)
    inputs, truth, actual = [], [], []
    def capture(module, values):
        actual.append(values[0])
    hook = locator.location.register_forward_pre_hook(capture)
    try:
        for row in d['rows']:
            path = SOURCE/'references/cases'/row['id']/'reference/mesh.npz'
            assert digest(path)==row['reference_sha256']['mesh.npz']
            xyz = torch.tensor(joints(row['id'])[[16,17,18,19,20,21]])
            camera = read(path_for(row,'base')/'cameras.json')
            cams = torch.stack([BASE.lift.camera_vector(c) for c in camera])
            uv,depth = BASE.project_joints(xyz[None],cams[None])
            assert depth.min()>0. and ((uv>=0)&(uv<=1)).all()
            truth.append(uv[0])
            for look in LOOKS:
                folder = path_for(row,look)
                assert read(folder/'cameras.json')==camera
                frames = BASE.lift.normalize(BASE.frames(folder,camera))
                locator(frames)
            inputs.append(torch.stack(actual))
            actual.clear()
    finally:
        hook.remove()
    return torch.stack(inputs),torch.stack(truth)


def targets(uv, size):
    height,width = size
    yy,xx = torch.meshgrid(torch.arange(height,dtype=torch.float32)+.5,
                           torch.arange(width,dtype=torch.float32)+.5,indexing='ij')
    grid = torch.stack((xx,yy),dim=-1)
    delta = grid-uv[...,None,None,:]*torch.tensor([width,height])
    return (-.5*delta.square().sum(-1)/1.1**2).flatten(-2).softmax(-1)


@torch.no_grad()
def metric(head, inputs, uv):
    size = torch.tensor([256.,192.])
    output=[]
    for look in range(inputs.shape[1]):
        X = inputs[:,look].flatten(0,1)
        prediction = torch.cat([BASE.decode_pixels(head(x)) for x in X.split(20)])
        error = ((prediction-uv.flatten(0,1))*size).norm(dim=-1)
        output.append(dict(wrist_px=float(error[:,4:].mean()),all_px=float(error.mean())))
    return dict(zip(LOOKS,output,strict=True))


def trial(initial, split, seed, images, centers, val_images, val_uv):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+10)
    head = deepcopy(initial).train().requires_grad_(True)
    optim = torch.optim.AdamW(head.parameters(),lr=.00025,weight_decay=.003)
    folder = ROOT/'results'/split/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    best = None
    track = []
    for step in range(1,STEPS+1):
        pose = torch.randint(len(images),(6,),generator=rng)
        cameras = torch.randint(images.shape[2],(6,),generator=rng)
        augment = torch.randint(1,3,(6,),generator=rng)*(torch.rand(6,generator=rng)<.5)
        look = augment if split=='mixed_wall' else torch.zeros_like(augment)
        logits = head(images[pose,look,cameras]).flatten(-2).log_softmax(-1)
        per_joint = -(centers[pose,cameras]*logits).sum(-1)
        loss = (per_joint*torch.tensor([1.,1.,1.,1.,2.,2.])).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),4.,error_if_nonfinite=True)
        optim.step()
        if step%100==0:
            head.eval()
            result = metric(head,val_images,val_uv)
            score = (.5*(result['wall_1']['wrist_px']+result['wall_2']['wrist_px'])
                     +.5*result['base']['wrist_px'])
            row = dict(step=step,stats=result,score=score)
            track.append(row)
            if best is None or score<best['score']:
                best=row
                torch.save(head.state_dict(),folder/'weights.pt')
            head.train()
    path = folder/'weights.pt'
    report = dict(**best,seed=seed,history=track,path=path.relative_to(ROOT).as_posix(),sha256=digest(path))
    write(folder/'training.json',report)
    print(split,seed,best,flush=True)
    return report


def main():
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    locator = runtime.original.locator.eval()
    images,uv = feats(locator,'train')
    validate,truth = feats(locator,'val')
    centers = targets(uv,images.shape[-2:])
    print('captured features',images.shape,validate.shape,flush=True)
    output = {}
    for profile in ('base_only','mixed_wall'):
        fits = [trial(locator.location,profile,seed,images,centers,validate,truth) for seed in SEEDS]
        picked = sorted(fits,key=lambda row:row['score'])[1]
        output[profile] = dict(trials=fits,picked=picked)
    write(ROOT/'results/selection.json',dict(original=metric(locator.location,validate,truth), profiles=output,
          plan=digest(ROOT/'plan.md'), manifests={split:digest(ROOT/f'{split}.json') for split in ('train','val')}))


if __name__=='__main__':
    main()
