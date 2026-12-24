"""Exact frozen-context continuation of UpperPose, supervised via shared FK."""
import torch
from azimuth.prediction.unified._core.upper_model import ARM

def forward(model,body,data):
    scale=model.checkpoint_stats()['target_scale'][:66].reshape(22,3)
    pose=data['seed'].clone()
    for side,joints in enumerate(ARM):
        raw=model.regressors[side](data['ctx'][:,side])-data['base'][:,side]
        delta=raw.reshape(-1,4,3)*scale[list(joints)]
        pose[:,list(joints)]=data['seed'][:,list(joints)]+.65*(delta/.65).tanh()
    j=torch.vmap(lambda q,t:body(q,t,mesh=False)[1])(pose,data['t'])
    return pose,j

def errors(model,body,data):
    pose,j=forward(model,body,data)
    e=(j-data['truth'])*1000
    dist=e.norm(dim=-1)
    wrist=dist[:,20:22].mean(-1)
    elbow=dist[:,18:20].mean(-1)
    palm=dist[:,[25,31,40,46]].mean(-1)
    angle=(pose[:,list(sum(ARM,()))]-data['target'][:,list(sum(ARM,()))]).norm(dim=-1).mean(1)
    return dict(wrist=wrist,elbow=elbow,palm=palm,angle=angle),e[:,18:22]

def loss(model,body,data):
    metrics,e=errors(model,body,data)
    pair=(e[:16:2]-e[1:16:2]).norm(dim=-1).mean()
    parts={k:v.mean() for k,v in metrics.items()}
    return (parts['wrist']+.45*parts['elbow']+.5*parts['palm']+12*parts['angle']+.12*pair)/20,dict(**parts,pair=pair)
