"""Audit frozen files and compare input-only inference with held-out evaluation."""
import json
from pathlib import Path
import numpy as np
import torch
import full_body as study

S=study.S
project=S.parents[2]
counts={}
for run in ('train','train_lower'):
    folder=S/'results'/run
    meta=study.read(folder/'training.json')
    assert study.shared.lift.digest(folder/'weights.pt')==meta['weights_sha256']
    for seal in ('development_sha256.json','assessment_sha256.json'):
        receipt=study.read(folder/seal)
        for path,digest in receipt.items():
            assert study.shared.lift.digest(project/path)==digest,path
        counts[f'{run}/{seal}']=len(receipt)
    model,normal=study.saved_model(run=='train_lower')
    assert model.head[-1].out_features==69
    state=torch.load(folder/'weights.pt',weights_only=True,map_location='cpu')
    assert state['normal']['fixed'].shape==(55,3)

for filename in ('pose.npz','mesh.npz'):
    with np.load(S/'demo/lower/fullbody'/filename) as batch, np.load(S/'demo/input_only_prediction'/filename) as single:
        assert set(batch.files)==set(single.files)
        for key in batch.files:
            np.testing.assert_allclose(batch[key],single[key],rtol=1e-5,atol=2e-6)

groups={role:{row['family'] for row in study.rows(role)} for role in ('train','val','test')}
assert not (groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
sources=[*S.glob('*.py'),S/'protocol.md',study.ENCODER,study.LOWER_ENCODER,project/'model/chair.json',
         *(S/'references'/f for f in ('examples_train.json','examples_dev.json','examples.json'))]
study.write(S/'verification.json',dict(sealed_files_checked=counts,group_counts={k:len(v) for k,v in groups.items()},
    input_only_matches_batched_evaluation=True,predicted_rotations=22,predicted_parameters=69,
    fingerprints=study.shared.shared.signature(project,sources)))
print(json.dumps(dict(sealed_files_checked=counts,input_only_matches_batched_evaluation=True),indent=2))
