"""Bind frozen local calibration signals to their original SMPL-X training labels."""

import numpy as np
import torch
from torch.nn.functional import normalize

from unified_v1._core.collision import _body_regions


SIDES = ("left", "right")
SOLE = ("heel", "forefoot")
PALM = ("heel", "radial", "ulnar")
FIELDS = (("foot_xyz_m", "foot", 300.), ("hand_xyz_m", "hand", 300.),
          ("palm_normal", "palm_normal", 20.))


def surface_sites(vertices, joints, feet, palms):
    stations = []
    for indices in feet:
        patch=vertices[indices]
        lowest=patch[:,2].topk(min(6,len(indices)),largest=False).indices
        stations.append(patch[lowest].mean(0))
    surface=vertices[palms].mean(dim=-2)
    base,radial,ulnar=surface.unbind(dim=1)
    sign=vertices.new_tensor([-1.,1.])[:,None]
    normals=sign*normalize(torch.linalg.cross(radial-base,ulnar-base),dim=-1)
    return dict(foot_xyz_m=torch.stack(stations),
                hand_xyz_m=torch.cat((joints[[20,21],None],surface),dim=1),palm_normal=normals)


class DistalMapping:
    def __init__(self, body, palm_regions):
        sole=_body_regions(body.template)
        feet=[np.asarray(sole[side][part]) for side in SIDES for part in SOLE]
        palms=np.array([[palm_regions[side][part] for part in PALM] for side in SIDES],dtype=np.int64)
        if (not all(len(ids) for ids in feet) or palms.shape!=(2,3,4) or palms.min()<0
                or palms.max()>=len(body.template)):
            raise ValueError("Original heel/forefoot or palm surface mapping unavailable")
        indices=np.unique(np.concatenate((*feet,palms.flatten())))
        self.vertex_indices=torch.tensor(indices,dtype=torch.long)
        self.feet=[torch.tensor(np.searchsorted(indices,ids)) for ids in feet]
        self.palms=torch.tensor(np.searchsorted(indices,palms))

    def sites(self, sampled_vertices, joints):
        return surface_sites(sampled_vertices,joints,self.feet,self.palms)


class DistalTargets:
    def __init__(self, mapping, evidence):
        self.mapping=mapping
        self.vertex_indices=mapping.vertex_indices
        self.targets={}
        for value,key,scale in FIELDS:
            weights=evidence[f"{key}_confidence"]
            valid=weights>0
            if valid.any():
                self.targets[value]=(valid,weights[valid],evidence[value][valid],scale)
        if not self.targets:
            raise ValueError("No supported distal targets")

    def loss(self, vertices, joints):
        sites=self.mapping.sites(vertices,joints)
        terms=[]
        for name,(valid,weights,target,scale) in self.targets.items():
            squared=((sites[name][valid]-target)*scale).square().sum(-1)
            terms.append((weights*128.*(torch.sqrt(1.+squared/64.)-1.)).sum()/weights.sum())
        return torch.stack(terms).mean()

    def receipt(self, vertices, joints):
        sites=self.mapping.sites(vertices,joints)
        residuals={}
        for name,(valid,weights,target,_) in self.targets.items():
            actual=sites[name][valid]
            if name=="palm_normal":
                error=torch.rad2deg(torch.acos((actual*target).sum(-1).clamp(-1.,1.)))
            else:
                error=(actual-target).norm(dim=-1)*1000.
            residuals[name]=dict(mask=valid.tolist(), target=target.tolist(), weights=weights.tolist(),
                                 actual=actual.tolist(), residual=error.tolist(),
                                 unit="degree" if name=="palm_normal" else "mm")
        return residuals
