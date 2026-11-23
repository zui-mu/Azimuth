"""Continue the three C checkpoints with matched draws and a clearance-loss ablation."""
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name('direct_pose_geometry_study')
sys.path.insert(0,str(PRIOR))
import direct_data as data_module
import train_direct as original
from direct_model import digest, loaded, model_inputs, read, write
from azimuth.training.mesh_training import CONTACT_SCALE_M

RESULTS = HERE/'results'
PROFILES = ('original_loss','clearance')
STEPS = 400
MARGIN_M = .0012


class ClearanceLoss:
    """Apply the original C supervision with a positive separation target."""
    def __init__(self, source):
        self.source = source

    def vertices(self, q, t):
        return self.source.vertices(q,t)

    def losses(self, predicted, reference):
        current = self.source
        terms = current.losses(predicted,reference)
        lowest = predicted[...,2].amin(dim=1)
        floor = (current.floor_z + MARGIN_M - lowest).relu()/CONTACT_SCALE_M
        low, high = current.chair_boxes.unbind(1)
        points = predicted[:,:,None,:]
        signed_box_depth = torch.minimum(points-low,high-points).amin(dim=-1).amax(dim=1)
        box = (signed_box_depth + MARGIN_M).relu()/CONTACT_SCALE_M
        return dict(terms,floor_penetration=floor.square().mean(),
                    chair_penetration=box.square().sum(-1).mean())


def trial(runtime,source,normal,data,val,neutral,profile,start):
    seed=start['seed']
    parent=RESULTS/profile/f'seed_{seed}'
    parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1200)
    model=loaded(source,start,'C').train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00009,weight_decay=.003)
    indices=torch.arange(len(data.items))
    triplets=torch.tensor(data_module.TRIPLES)
    signature=sha256()
    history,best=[],None
    for step in range(1,STEPS+1):
        ix,views,batch=original.updater(runtime,data,model,normal,rng,optimizer,indices,triplets,True)
        signature.update(ix.numpy().tobytes()+views.numpy().tobytes())
        if step%100==0:
            stats=original.summarize(original.evaluate(runtime,model.eval(),normal,val,neutral))
            score=dict(step=step,loss=batch,metrics=stats)
            if best is None or original.rank(score)<original.rank(best):
                best=score
                torch.save(model.state_dict(),parent/'weights.pt')
            history.append(score)
            model.train()
            print(profile,seed,score,flush=True)
    file=parent/'weights.pt'
    record=dict(**best,seed=seed,source_step=start['step'],source_sha256=start['sha256'],
                samples=signature.hexdigest(),path=file.relative_to(HERE).as_posix(),sha256=digest(file),history=history)
    write(parent/'training.json',record)
    return record


def checkpoint(source,row):
    from direct_model import DirectPose
    file=HERE/row['path']
    assert digest(file)==row['sha256']
    model=DirectPose(source,True)
    model.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
    return model.eval()


def run():
    clock=perf_counter()
    old_file=PRIOR/'results/selection.json'
    old=read(old_file)
    for name,sha in old['sealed'].items():
        assert digest(PRIOR/name)==sha
    runtime,source,normal=model_inputs()
    data=data_module.capture(runtime,'train')
    val=data_module.capture(runtime,'val')
    assert dict(**data.receipt,**val.receipt)==old['receipt']
    neutral=original.neutrals(val,data_module.ARCHIVE)
    print('loaded',len(data.items),'training sets',len(val.items),'validation sets',flush=True)
    profiles={}
    base_models=data.widgets
    for profile in PROFILES:
        data.widgets=base_models if profile=='original_loss' else [ClearanceLoss(mesh) for mesh in base_models]
        trials=[trial(runtime,source,normal,data,val,neutral,profile,start) for start in old['results']['C']['trials']]
        profiles[profile]=dict(trials=trials,representative=sorted(trials,key=original.rank)[1])
    orders=[[x['samples'] for x in profiles[key]['trials']] for key in PROFILES]
    assert orders[0]==orders[1]
    write(RESULTS/'selection.json',dict(profiles=profiles,source_selection_sha256=digest(old_file),
          sealed={name:digest(HERE/name) for name in ('plan.md','continue_contact.py','assess_continuation.py',
                                                       'build_holdout.py','render_holdout.py')},
          elapsed_seconds=perf_counter()-clock))
    print('six continued checkpoints frozen',flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
