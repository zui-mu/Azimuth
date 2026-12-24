"""Score only, no trainable updates. Compare discretizations on the same poses."""
from .sweep import *
from training.losses.arm_torso_clearance import ArmTorsoClearance
from training.evaluation.candidate_metrics import table
from training.datasets.target_decoder_dataset import load_reference_pose


@torch.no_grad()
def main():
    assert (D/'sealed.json').exists()
    setup()
    torch.set_num_threads(1)
    m,_,_=model(0)
    variants=dict(full=ArmTorsoClearance(m.body),dense=ArmTorsoClearance(m.body,candidate_faces=64),
                  sparse=ArmTorsoClearance(m.body,hand_cap=32,forearm_cap=32))
    records=read(L/'manifests/combined_development_v2.json')['rows']
    ids=read(T/'score_ids.json')
    results=[]
    for r in records:
        if r['hand_state']!='thigh':continue
        i=ids.index(r['sample_id'])
        q,t=load_reference_pose(R/r['pose'])
        gt=m.body(q,t)[0][None]
        route=torch.tensor([read(D/'dual'/f'{i:03}.json')['B']['gate_route']])
        v=torch.from_numpy(np.load(T/'B'/f'{i:03}.npz')['pre_vertices'])[None]
        result=dict(i=i,reference=variants['full'](gt,gt,route)[0].item())
        for k,fn in variants.items():
            result[k]=fn(v,gt,route)[0].item()
        results.append(result)
    table(D/'clearance_check.csv',results)
if __name__=='__main__':main()
