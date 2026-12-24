"""Freeze the public-only checkpoint sweep before rollout."""
from experiments.transfer.replay import *
from datetime import datetime,timezone
T=Path(os.environ['T'])
if __name__=='__main__':
    for root,digest in [(T,'e86b073c4df7728790ee6a66f482486d186e8bf1977bf9adb0d4b93da45dd501'),(N,'f9f2f7cf13a94bd30ee252cd384697093410a231f8984da9c09c0507aacffb99'),(L,'42c42bb8434555cf8504286c59bca24d4c24bf0f55de2ca2b4b58b841182cafa')]:
        assert sha(root/'handoff.json')==digest
        h=read(root/'handoff.json')
        for k,v in h['files'].items():
            if root==L and k!='manifests/combined_development_v2.json':continue
            assert sha(root/k)==(v['sha256'] if isinstance(v,dict) else v),k
    for k,v in read(T/'handoff.json')['source'].items():assert sha(Path(k))==v
    m=read(L/'manifests/combined_development_v2.json')['rows']
    ids=read(T/'score_ids.json')
    indexes=[ids.index(x['sample_id']) for x in m]
    assert len(set(indexes))==108 and all(x['family_id']!='contact_validation_low_right_01' for x in m)
    hashes=read(T/'training_summary.json')['hashes']
    for k,v in hashes.items():assert sha(T/'formal'/k)==v
    for a in 'AB':
        s=read(T/a/'seal.json')
        assert all(sha(T/a/k)==v for k,v in s['files'].items())
    path=D/'protocol_course9t1.json'
    assert not path.exists()
    emit(path,dict(status='FROZEN',utc=datetime.now(timezone.utc).isoformat(),inputs=sha(T/'inputs.json'),ids=sha(T/'score_ids.json'),
        public=indexes,excluded=sorted(set(range(120))-set(indexes)),split='public development 36+18+54 only, historical 48 reference only',
        models=read(B)['models'],checkpoints=hashes,source={str(p):sha(p) for k in ('training','experiments','src') for p in Path(k).rglob('*.py')},
        sweep='0 and 1200 paired archived + live shared check, 100:100:1100 exact, obstacle_v5 per branch unchanged; CPU serial 4/1 op, cv2 2. 2h target 3h limit UTC 03:19. zero updates',
        policies=['A','B','B unless self collision, A clear with no new environment failure','lexicographic self, environment, failed predicted hand contact count, reprojection px, B ties; post for final','same order pre only then one refinement'],
        scoring='unchanged course9 independent after seal. public strict post descending, lost A successes ascending, body errors ascending, earlier step. require no A losses, no new body errors, new54 net >=3, post MPJPE22 worst regression <=5mm for single model recommendation',
        diagnostics='pre/post actions, feet, hands, body, CAD, MPJPE, rotations, contact, appearance, runtime, upper count, exact, stage and training gradients; historical protection 12 archived only'))
    path.with_suffix('.sha256').write_text(sha(path))
    print(sha(path),read(path)['excluded'])
