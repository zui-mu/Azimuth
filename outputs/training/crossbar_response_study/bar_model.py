"""Add a compact residual that can condition on skinned shin obstacle distances."""
import torch
from torch import nn

from bar_data import frozen_source
from contact_model import INPUT_WIDTH, local_geometry
from azimuth.training.mesh_training import _BodySubset
from azimuth.training.pose_net import unpack_pose

MODES=("control","shin","shin_pair")
FOOT=(7,8,10,11)


def closest_obstacle(points, geometry):
    distances=local_geometry(points,geometry)[...,4:8]
    indices=distances[...,0].argmin(dim=1)
    return distances[torch.arange(len(points),device=points.device),indices]


class ShinSurface(nn.Module):
    def __init__(self, body):
        super().__init__()
        height=body.template[:,1]
        bands=[]
        for knee,ankle,foot in ((4,7,10),(5,8,11)):
            above,bottom=body.rest_joints[[knee,ankle],1]
            within=((height<=above+.015) & (height>=bottom-.025) &
                    (body.weights[:,[knee,ankle,foot]].sum(dim=1)>.65))
            upper=height>=(above+bottom)/2
            bands.extend([(within&upper).nonzero().flatten(),(within&~upper).nonzero().flatten()])
        assert all(len(ids)>0 for ids in bands)
        self.skin=_BodySubset(body,torch.cat(bands))
        self.counts=[len(ids) for ids in bands]

    def forward(self, q, t, geometry):
        surface,_=torch.vmap(self.skin)(q,t)
        cues=[closest_obstacle(p,geometry) for p in surface.split(self.counts,dim=1)]
        return torch.cat(cues,dim=1)


def paired_displacement(joints):
    feet=joints[:,FOOT]-joints[:,:1]
    first,second=feet.chunk(2)
    return second-first


class CrossbarPose(nn.Module):
    def __init__(self, previous, body, mode):
        super().__init__()
        assert mode in MODES
        self.previous=previous.requires_grad_(False).eval()
        self.surface=ShinSurface(body)
        self.mode=mode
        width=previous.head.encode[0].normalized_shape[0]+16
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,80),nn.SiLU(),
                                nn.Linear(80,len(previous.indices)))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def extract(self,tokens):
        prior=self.previous
        raw, cues, anchors=prior.evidence(tokens)
        correction,_,_=prior.head(torch.cat((raw,cues),dim=1),anchors,False)
        base=raw.index_add(1,prior.indices,correction)
        if self.mode=="control":
            obstacle=base.new_zeros((len(base),16))
        else:
            q,t=unpack_pose(raw*prior.scale+prior.mean,prior.fixed)
            obstacle=self.surface(q,t,tokens[:,0,INPUT_WIDTH:])
        return base,torch.cat((base,cues,obstacle),dim=1)

    def forward(self,tokens):
        base,features=self.extract(tokens)
        return base.index_add(1,self.previous.indices,self.head(features))


def initialize(runtime, source, norm, seed, mode, seal=None):
    previous, weight=frozen_source(runtime,source,norm,seed,seal)
    return CrossbarPose(previous,runtime.body,mode),weight

