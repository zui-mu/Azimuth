"""Fixed 600-step descriptive comparison; never changes model selection."""
import torch
import geometry_study as study

S=study.S
torch.set_num_threads(4);torch.set_num_interop_threads(1)
decision_hash=study.base.shared.lift.digest(S/'results/decision.json')
files=[S/'analysis_addendum.md',S/'results/decision.json',
       *(S/'results'/mode/'weights_last.pt' for mode in ('surface','geometry'))]
study.base.write(S/'results/fixed_budget_sha256.json',study.base.shared.shared.signature(S.parents[2],files))
body,chair,locator=study.base.runtime()
mesh=study.MeshTraining(body,chair)
data=study.base.load('test',body,locator,True)
results={}
with torch.no_grad():
    for mode in ('surface','geometry'):
        state=torch.load(S/'results'/mode/'weights_last.pt',weights_only=True,map_location='cpu')
        assert state['step']==600
        model=study.base.FullBodyNet(state['input_features']).eval();model.load_state_dict(state['state'])
        results[mode]=study.evaluate(body,chair,mesh,data,model,state['normal'])
        print(mode,results[mode]['aggregate'],flush=True)
assert study.base.shared.lift.digest(S/'results/decision.json')==decision_hash
study.base.write(S/'results/fixed_budget_evaluation.json',dict(decision_sha256=decision_hash,steps=600,results=results))
