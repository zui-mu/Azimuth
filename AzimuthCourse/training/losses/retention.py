"""Teacher filtering and S3 surface loss, public train rows only."""
import torch
from .paired_upper import forward,loss
from .arm_torso_clearance import ArmTorsoClearance

class Retention:
    def __init__(self,body,refs):
        self.body,self.refs=body,refs
        self.gap=ArmTorsoClearance(body,hand_cap=48,forearm_cap=48)

    def terms(self,m,batch,indices,geometry):
        base,info=loss(m,self.body,batch)
        q,j=forward(m,self.body,batch)
        target=batch['truth'][:,16:22]
        teacher=batch['teacher'][:,16:22]
        good=((teacher-target).norm(dim=-1).reshape(-1,3,2).amax(1)<.030)
        delta=(j[:,16:22]-teacher).norm(dim=-1).reshape(-1,3,2)/.020
        keep=torch.nn.functional.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none').mean(1)
        preserve=(keep*good).sum()/good.sum().clamp_min(1)
        info.update(kept=good.sum())
        geo=base*0
        if geometry:
            # one appearance per pair, balanced by side
            idx=list(range((indices[0]//2+indices[8]//2)%2,16,2))
            v=torch.vmap(lambda a,t:self.body(a,t)[0])(q[idx],batch['t'][idx])
            ref=self.refs[[indices[i] for i in idx]]
            geo,d=self.gap(v,ref,torch.zeros(len(idx),2,dtype=torch.long))
            info.update(valid=d['arm_valid_points'],active=d['arm_active_points'])
        return [base,preserve,geo],info
