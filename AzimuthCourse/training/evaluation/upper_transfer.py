"""Selection on unrefined Regression output only."""
import torch
from training.losses.paired_upper import errors

@torch.no_grad()
def evaluate(model,body,streams,group):
    result={}
    for prefix,data in zip(('legacy','train','dev'),streams):
        metrics,_=errors(model,body,data)
        for k,y in metrics.items():
            result[prefix+'_'+k]=float(y.mean())
            if prefix=='dev':
                for split,mask in [('new',group),('known',~group)]:
                    result[split+'_'+k]=float(y[mask].mean())
    result['cost']=sum(weight*(result[k+'_wrist']+.45*result[k+'_elbow']+.5*result[k+'_palm'])
                       for k,weight in [('new',.7),('known',.3)])
    return result
