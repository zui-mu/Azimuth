"""Verify frozen training inputs, checkpoints, selection, and input-only inference."""
import numpy as np
import torch
import geometry_study as study

S=study.S
root=S.parents[2]
checked={}
for name in ('development_sha256.json','assessment_sha256.json','fixed_budget_sha256.json'):
    receipt=study.base.read(S/'results'/name)
    for relative,digest in receipt.items():
        path=(root/relative).resolve()
        assert path.is_relative_to(root)
        assert study.base.shared.lift.digest(path)==digest,relative
    checked[name]=len(receipt)

decision=study.base.read(S/'results/decision.json')
assert study.base.shared.lift.digest(S/'results/decision.json')==study.base.read(S/'results/fixed_budget_evaluation.json')['decision_sha256']
baseline=study.base.read(S/'results/source_validation.json')['aggregate']
expected=min(decision['runs'],key=lambda n:study.rank(decision['runs'][n]['selected_metrics']))
if decision['runs'][expected]['selected_step']==0:expected='source'
assert decision['selected']==expected
changed={}
source,_=study.base.saved_model(True)
for name in ('surface','geometry'):
    model,normal=study.load_model(name)
    meta=study.base.read(S/'results'/name/'training.json')
    assert study.eligible(meta['selected_metrics'],baseline)
    assert model.head[-1].out_features==69
    delta=(model.head[-1].weight-source.head[-1].weight).abs().sum(1)
    changed[name]=int((delta>0).sum())
    saved=torch.load(S/'results'/name/'weights.pt',weights_only=True,map_location='cpu')
    assert saved['step']==meta['selected_step']
    assert saved['normal']['fixed'].shape==(55,3)

for filename in ('pose.npz','mesh.npz'):
    with np.load(S/'demo/prediction'/filename) as batch,np.load(S/'demo/input_only'/filename) as direct:
        assert set(batch.files)==set(direct.files)
        for key in batch.files:np.testing.assert_allclose(batch[key],direct[key],atol=2e-6,rtol=1e-5)

hashes=study.base.shared.shared.signature(root,[*S.glob('*.py'),S/'protocol.md',S/'results/decision.json',
    *(S/'results'/name/'weights.pt' for name in ('surface','geometry'))])
study.base.write(S/'verification.json',dict(sealed_files_checked=checked,selected=expected,
    changed_output_weight_rows=changed,input_only_matches_batch=True,fingerprints=hashes))
print(dict(sealed_files_checked=checked,selected=expected,changed_output_weight_rows=changed,input_only_matches_batch=True))
