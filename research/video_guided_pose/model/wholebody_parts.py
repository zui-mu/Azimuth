"""Whole-body residual driven by each node's local silhouette evidence."""
import torch

from ..geometry.wholebody_parts import joint_parts
from .wholebody import (FEATURES, WholeBodyNet, bounded_pose, rotation_mask)

SCHEMA = "azimuth-three-view-wholebody-parts/1"
PART_FEATURES = tuple(k for k in FEATURES if k!="contour")+("part_contour",)


class PartWholeBodyNet(WholeBodyNet):
    def __init__(self,parents):
        super().__init__(parents)
        self.register_buffer("joint_part_ids",torch.from_numpy(joint_parts()[:22]))

    def forward(self,sample):
        contour=sample["part_contour"]
        valid=contour[...,7:8]
        encoded=torch.cat((contour[...,:5]/24.,torch.log1p(contour[...,5:6])/5.,contour[...,6:]),dim=-1)
        local=(self.contours(encoded)*valid).sum(dim=-3)/valid.sum(dim=-3).clamp_min(1.)
        local=local.index_select(-2,self.joint_part_ids)
        nodes=sample["nodes"]
        contextual=self.combine(torch.cat((nodes,local),dim=-1))
        shift,rot=self.residual(nodes+.25*contextual,sample["views"],sample["valid"])
        support=rotation_mask(sample["points"],sample["support"],sample["distal"])
        return bounded_pose(sample["q"],sample["t"],shift*10.,rot[...,:3],support,training=self.training)


def load_part_model(state,body,receipt):
    expected=dict(schema=SCHEMA,features=PART_FEATURES,parents=list(body.parents),
                  template_sha256=receipt["inputs"]["template_sha256"],detector_sha256=receipt["detector_sha256"])
    if any(state.get(k)!=v for k,v in expected.items()):
        raise ValueError("Part weight and runtime contracts disagree")
    model=PartWholeBodyNet(body.parents)
    model.load_state_dict(state["state"],strict=True)
    return model.eval(),state["step"]

