"""Bounded whole-body residual for the sealed three-view silhouette baseline."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from azimuth.body import axis_angle_to_matrix
from .residual import ResidualPoseNet, compose_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json
from ..dataset.contracts import check_hash


# Two non-collinear observed directions support rotation of a chain.
CHAINS = ((1,4,7),(2,5,8),(16,18,20),(17,19,21))
SHIFT_M = .08
ROOT_RAD = math.radians(12.)
LOCAL_RAD = math.radians(15.)
SCHEMA = "azimuth-three-view-wholebody/1"
FEATURES = ("q","t","nodes","views","valid","contour","points","support","distal")


def independence(a,b):
    return torch.linalg.cross(a,b).norm(dim=-1) >= .25*(a.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1.e-6)


def rotation_mask(points, support, distal=None):
    mask = torch.zeros(*support.shape[:-1],22,dtype=torch.bool,device=support.device)
    hips = points[...,2,:]-points[...,1,:]
    torso = (points[...,16,:]+points[...,17,:]-points[...,1,:]-points[...,2,:])*.5
    torso_ok = support[...,[1,2,16,17]].all(dim=-1) & independence(hips,torso)
    mask[...,0] = torso_ok
    mask[...,3] = torso_ok
    for a,b,c in CHAINS:
        u = points[...,b,:]-points[...,a,:]
        v = points[...,c,:]-points[...,b,:]
        ready = support[...,[a,b,c]].all(dim=-1) & independence(u,v)
        mask[...,a] = ready
        mask[...,b] = ready
    if distal is not None:
        for i,j in enumerate((20,7,21,8)):
            mask[...,j] = support[...,j] & distal[...,i]
    return mask


def bounded_vector(value, limit):
    return value * limit * torch.rsqrt(1.+value.square().sum(dim=-1,keepdim=True))


def bounded_pose(q,t,shift,angles,mask,*,training=False):
    limit = angles.new_tensor([ROOT_RAD]+[LOCAL_RAD]*21)[...,None]
    rotvec = bounded_vector(angles,limit) * mask[...,None]
    matrix = axis_angle_to_matrix(rotvec)
    identity = torch.eye(3,dtype=q.dtype,device=q.device)
    increment = (matrix-identity)[...,:,:2].transpose(-1,-2).reshape(*angles.shape[:-1],6)
    q1,t1,_ = compose_pose(q,t,bounded_vector(shift,SHIFT_M),increment,preserve_identity=not training)
    # Retain bit-exact masked axes in training as well, while letting
    # supported joints differentiate through the identity initialization.
    head = torch.where(mask[...,None],q1[...,:22,:],q[...,:22,:])
    return torch.cat((head,q1[...,22:,:]),dim=-2),t1,rotvec


class WholeBodyNet(nn.Module):
    def __init__(self,parents):
        super().__init__()
        self.residual = ResidualPoseNet(parents)
        self.contours = nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,21))
        self.combine = nn.Linear(42,21)

    def forward(self, sample):
        mask = sample["contour"][...,7:8]
        contour = (self.contours(sample["contour"])*mask).sum(dim=-2)/mask.sum(dim=-2).clamp_min(1.)
        nodes = sample["nodes"]
        contextual = self.combine(torch.cat((nodes,contour.unsqueeze(-2).expand_as(nodes)),dim=-1))
        shift,rot = self.residual(nodes+.25*contextual,sample["views"],sample["valid"])
        supported = rotation_mask(sample["points"],sample["support"],sample["distal"])
        return bounded_pose(sample["q"],sample["t"],shift*10.,rot[...,:3],supported,training=self.training)


def load_sample(folder, expected=None):
    receipt_path = folder/"runtime.json"
    if expected is not None:
        check_hash(receipt_path,expected)
    receipt = read_json(receipt_path)
    if receipt["schema"] != SCHEMA:
        raise ValueError("Invalid whole-body runtime schema")
    for path,h in receipt["seal"].items():
        check_hash(folder/path,h)
    with np.load(folder/"features.npz",allow_pickle=False) as archive:
        raw = {name:torch.from_numpy(archive[name]) for name in FEATURES}
    dims = ((55,3),(3,),(22,21),(3,22,8),(3,22),(3,8),(22,3),(22,),(4,))
    if any(t.shape!=dim or not t.isfinite().all() for t,dim in zip(raw.values(),dims,strict=True)):
        raise ValueError("Invalid whole-body feature shape or nonfinite input")
    if any(raw[key].dtype != torch.bool for key in ("valid","support","distal")):
        raise ValueError("Invalid runtime validity mask")
    if any(raw[key].dtype != torch.float32 for key in FEATURES if key not in ("valid","support","distal")):
        raise ValueError("Invalid runtime numeric dtype")
    return raw,receipt


def load_model(weights,body,receipt):
    state = torch.load(weights,map_location="cpu",weights_only=True)
    keys = dict(schema=SCHEMA,features=FEATURES,parents=list(body.parents),template_sha256=receipt["inputs"]["template_sha256"],
                detector_sha256=receipt["detector_sha256"])
    if any(state.get(k) != v for k,v in keys.items()):
        raise ValueError("Weight and runtime contracts disagree")
    model = WholeBodyNet(body.parents)
    model.load_state_dict(state["state"],strict=True)
    return model.eval(),state["step"]


def save_prediction(model,body,sample,output):
    from azimuth.body import save_pose
    from ..assets.roundtrip import write_json

    output.mkdir(parents=True,exist_ok=False)
    with torch.inference_mode():
        q,t,rot = model(sample)
        vertices,joints = body(q,t)
    if not all(v.isfinite().all() for v in (q,t,vertices,joints)):
        raise ValueError("Nonfinite reconstructed pose")
    save_pose(output/"pose.npz",q.numpy(),t.numpy())
    np.savez_compressed(output/"geometry.npz",vertices=vertices.numpy(),joints=joints.numpy(),
                        faces=body.faces,q_native=q.numpy(),t_native_m=t.numpy())
    write_json(output/"prediction.json",dict(
        pose_sha256=sha256(output/"pose.npz"), mesh_sha256=sha256(output/"geometry.npz"),
        rotation_delta_rad=rot.tolist(), native_translation_delta_m=(t-sample["t"]).tolist(),
        observed_rotation_mask=rotation_mask(sample["points"],sample["support"],sample["distal"]).tolist()))

