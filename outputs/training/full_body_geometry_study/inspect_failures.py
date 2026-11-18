"""Identify residual raw-mesh intersections without retraining on evaluation."""
import torch
import geometry_study as g
from azimuth.collision import assess_mesh

S=g.S
torch.set_num_threads(4)
body,chair,_=g.base.runtime()
evaluation=g.base.read(S/'results/evaluation.json')['results']['geometry']
failures=[]
with torch.no_grad():
    for style,result in evaluation['styles'].items():
        state=torch.load(S/'results/geometry/test'/f'{style}_predictions.pt',weights_only=True)
        for i,check in enumerate(result['geometry']['cases']):
            if not check['chair_intersection'] and check['floor_penetration_mm']<=.1:continue
            v,_=body(state['q'][i],state['t'][i])
            assessment=assess_mesh(v.numpy(),body.faces,chair,body.template)
            failures.append(dict(id=result['ids'][i],style=style,geometry=assessment))
g.base.write(S/'results/residual_failures.json',dict(failures=failures))
print('residual outputs',len(failures))
print('max floor mm',max(r['geometry']['ground_penetration_mm'] for r in failures))
print('max sampled chair mm',max(r['geometry']['maximum_sampled_penetration_mm'] for r in failures))
