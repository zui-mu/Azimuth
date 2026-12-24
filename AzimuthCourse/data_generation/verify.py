"""Independent completion gates. Does not call the inference or training pipeline."""
from .manifest import *
from .dataset import open_split
from training.datasets.local_correction_dataset import load_rows,batch_with_targets
from .observations import assets
from azimuth.prediction.unified.frontend import _asset_file
from azimuth.core.assets import unified_asset_files
import torch
import subprocess

def main():
    torch.set_num_threads(1)
    original=Path(os.environ['OLD'])
    prev=read(original/'handoff.json')
    assert all(sha(original/p)==h for p,h in prev['files'].items())
    assert all(sha(Path(p))==h for p,h in prev['source'].items())
    protocol=read(D/'protocol_course9d.json')
    assert {f.name:sha(f) for f in assets()}==protocol['detector']
    try:
        open_split('sealed_holdout')
    except PermissionError:
        pass
    else:
        raise AssertionError('sealed')
    constants=read(_asset_file(unified_asset_files(),'local_constants.json'))
    counts={}
    for split in ['train','development']:
        rows=open_split(split)
        local=load_rows(D/'manifests'/('local_'+split+'.json'))
        assert len(rows)==len(local)
        batch=batch_with_targets(local,constants,mode='local_constant')
        assert torch.isfinite(batch['x']).all() and all(torch.isfinite(x).all() for x in batch['target'].values())
        counts[split]=list(batch['x'].shape)
    b=a.BodyModel(T)
    drift=[]
    for g in families():
        assert len(g['rows'])==9
        for x in g['rows']:
            q,t=load_reference_pose(R/x['pose'])
            v,j=a.mesh(b,q.numpy(),t.numpy())
            with np.load(R/x['mesh']) as m:
                assert v.shape==(10475,3) and j.shape==(55,3)
                drift.append(float(max(abs(v-m['vertices']).max(),abs(j-m['joints_m']).max())))
    assert max(drift)<1e-6
    assert not (D/'observations/sealed_holdout').exists()
    assert read(D/'main.log')['status']=='verified' and 'SPEC_GRAPH_OK' in (D/'spec.log').read_text()
    assert not read(D/'arch.log')['failures']
    subprocess.run(['git','diff','--check'],check=True)
    result=dict(protocol_sha256=sha(D/'protocol_course9d.json'),course9_files=len(prev['files']),
        course9_source=len(prev['source']),local_features=counts,poses=len(drift),max_forward_delta_m=max(drift),
        sealed_denied=True,manifest=read(D/'main.log')['manifest_entries_checked'],spec='PASS',architecture='PASS',
        git_diff_check='PASS',optimizer_updates=0)
    save(D/'verification.json',result)
    print(result)
if __name__=='__main__':
    main()
