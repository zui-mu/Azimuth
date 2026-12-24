"""Prepare frozen visual features independently from label loading."""
from .replay import *
from training.datasets.transfer import load_transfer
from training.datasets.target_decoder_dataset import load_reference_pose
from azimuth.prediction.unified._core.contact_data import tensor_evidence
from azimuth.prediction.unified._core.local_calibration import predict_rows
from azimuth.prediction.unified.runtime import contact_geometry_inputs
from azimuth.prediction.unified._core.upper_model import ARM
import numpy as np

@torch.no_grad()
def main():
    setup()
    torch.set_num_threads(1)
    paths=resolve_bundle(B)
    local=torch.load(paths.pop('local_checkpoint'),weights_only=True)
    rows,_,audit=load_transfer(R,L,local)
    model=UnifiedV1(**paths).eval()
    net=model.regress
    captured={}
    def hook(s):
        def record(m,args,y):
            captured[s]=(args[0],y)
        return record
    for s in ('left','right'):
        net.backbone.base.part_residual[s+'_hand'].register_forward_hook(hook(s))
    streams=[]
    ids=[]
    for idx,stream in enumerate(rows):
        records=[] if idx==0 else read(L/'manifests'/('combined_'+('train' if idx==1 else 'development')+'_v2.json'))['rows']
        preds=predict_rows(stream,'local',local['constants'],local)
        pack=[]
        for i,(r,p) in enumerate(zip(stream,preds,strict=True)):
            if idx==0:
                for h in r['images']:
                    assert sha(R/h['path'])==h['sha256']
                cad,pose=r['furniture'],r['pose']
            else:
                cad,pose=records[i]['furniture'],records[i]['pose']
            tr=read_triplet(R/r['anchor'],R/cad,r['camera_ids'])
            x,c=load_inputs(tr)
            ev=tensor_evidence(p,r)
            geom=contact_geometry_inputs(tr.asset,1,x.device)
            _,detail=net(x[None].float()/127.5-1,c[None],*geom,evidence={k:v[None] for k,v in ev.items()})
            u=detail['upper']
            ctx,base=[torch.cat(z) for z in zip(captured['left'],captured['right'])]
            gt,t=load_reference_pose(R/pose)
            _,j=model.body(gt,t,mesh=False)
            _,initial=model.body(u['final_pose'][0],u['translation'][0],mesh=False)
            pack.append(dict(ctx=ctx,base=base,seed=u['seed_pose'][0],t=u['translation'][0],
                   target=gt,truth=j,initial=initial,baseline=u['final_pose'][0]))
            ids.append(dict(stream=idx,index=i,id=r['id'],family=r['family'],pose=r['numeric_pose_sha256'],anchor=r['pose_anchor'],
                source=r.get('source','legacy531'),active=r.get('active'),bank=r['bank'],rgb=[v['sha256'] for v in r['images']],
                cad=sha(R/cad),camera=sha(R/r['anchor']/'cameras.json'),label=sha(R/pose),evidence=evidence_digest(ev)))
        data={k:torch.stack([v[k] for v in pack]) for k in pack[0]}
        assert all(torch.isfinite(v).all() for v in data.values())
        streams.append(data)
        print(idx,len(pack),data['ctx'].shape,flush=True)
    torch.save(streams,D/'features.pt')
    emit(D/'dataset_manifest.json',ids)
    emit(D/'dataset_split_audit.json',audit)
if __name__=='__main__':main()
