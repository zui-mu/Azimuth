"""Condition an otherwise frozen C network on registered lower RGB observations."""
from types import SimpleNamespace

import torch

from evidence_data import (BENCH, HEIGHT, HERE, CAMERAS, CONFIDENCE, FEATURES, PIXELS, INITIAL,
                           archive, crop_stack, digest, oracle, predictions, read, starting_locator,
                           project_joints, triangulate_joints)
from height_model import LowerPose
from direct_model import DirectPose

RESULTS = HERE/"results"
FURNITURE = HERE.with_name("direct_contact_continuation")
MODES = ("previous_locator","trained_locator","reference")
SPLITS = {HEIGHT:{"train":(72,6),"val":(24,3),"blind":(36,3)},
          BENCH:{"train":(60,6),"val":(20,3),"blind":(30,3)},
          HERE:{"blind":(24,3)},FURNITURE:{"blind":(24,3)}}


class EvidencePose(LowerPose):
    def __init__(self, base):
        super().__init__(base)
        self.baseline.requires_grad_(False).eval()

    def forward(self, tokens):
        original = tokens[..., :FEATURES]
        with torch.no_grad():
            raw = self.baseline(original)
        xy = tokens[...,FEATURES:FEATURES+20].unflatten(-1,(10,2))
        score = tokens[...,FEATURES+20:]
        camera = original[...,CAMERAS]
        confidence = score.masked_fill(score<.20,0.)
        xyz, valid = triangulate_joints(xy,camera,confidence)
        projected,_ = project_joints(xyz,camera)
        error = ((xy-projected).norm(dim=-1)*confidence).sum(dim=1) / confidence.sum(dim=1).clamp_min(.01)
        furniture = original[:,0,2384:FEATURES]
        height = .45+.10*furniture[:,:1]
        ground = ((xyz[...,2]+height)/.1).clamp(-6.,6.).masked_fill(~valid,0.)
        features = torch.cat((raw,xyz.clamp(-1.,1.).flatten(1)*3.,valid.float(),
                              (error*6.).clamp(0.,4.),ground,furniture),dim=1)
        return raw.index_add(1,self.indices,self.lower(features))


def archive_capture(runtime, root, split):
    prior, sizes = archive.HERE, archive.SIZES
    try:
        archive.HERE, archive.SIZES = root, SPLITS[root]
        return archive.bench_capture(runtime,split)
    finally:
        archive.HERE, archive.SIZES = prior, sizes


def load_locator(saved):
    path = RESULTS/"locator.pt"
    assert digest(path)==saved["weight_sha256"] and digest(INITIAL)==saved["initial_sha256"]
    net = starting_locator()
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


def dataset(runtime, locator, root, split):
    data = archive_capture(runtime,root,split)
    crops = crop_stack(runtime.body,root,split)
    assert [(x["row"]["id"], x["look"]) for x in data.items]==crops.keys
    torch.testing.assert_close(data.tokens[...,CAMERAS],crops.cameras,atol=1e-6,rtol=0)
    old = (data.tokens[...,PIXELS].unflatten(-1,(10,2))+1.)/2.,data.tokens[...,CONFIDENCE]
    observed = dict(zip(MODES,(old,predictions(locator,crops),oracle(crops)),strict=True))
    return data,crops,observed


def conditioned(data, observation):
    xy, confidence = observation
    tokens = torch.cat((data.tokens,xy.flatten(-2),confidence),dim=-1)
    return SimpleNamespace(**dict(vars(data),tokens=tokens))


def source_base(source, row):
    path = HEIGHT/row["path"]
    assert digest(path)==row["sha256"]
    base = DirectPose(source,True)
    base.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return base.eval()


def final_model(source, record, prior):
    assert record["base_sha256"]==prior["sha256"]
    checkpoint=HERE/record["path"]
    assert digest(checkpoint)==record["sha256"]
    model=EvidencePose(source_base(source,prior))
    model.lower.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    return model.eval()
