"""Neutral SMPL-X skin sets. Placement ownership and P5C solver_core.sample_atlas."""
import numpy as np

from .ownership import ownership, REGIONS
from .regions import body_regions


PALM_SITES = {
    "left_palm": (4869, 4734, 4868, 4629, 4689, 4661, 4620, 4664, 4666, 5394, 5391, 4692),
    "right_palm": (7605, 7470, 7604, 7588, 7425, 7397, 7356, 7400, 7402, 8128, 8125, 7403),
}
# Lower posterior pelvis landmarks on licensed SMPL-X topology.
PELVIS_SITES = (4093, 4094, 6837, 6838)


def placement_sites(body):
    owners = np.asarray(ownership(body.weights.numpy(), body.faces)[0])
    return {name: np.flatnonzero(owners == name) for name in REGIONS}


def skin_sites(body):
    """P5C anatomical sites only. No optimization or sparse collision landmarks."""
    sites = placement_sites(body)
    for side, group in body_regions(body.template).items():
        sites.update({side + "_" + k: v for k, v in group.items()})
    sites["pelvis"] = np.array(PELVIS_SITES)
    v = body.template.numpy().astype(float) @ body.model_to_chair.numpy().T
    w = body.weights.numpy()
    for side, label in enumerate(("left","right")):
        ids = np.flatnonzero(w[:,[7+side,10+side]].sum(axis=1) > .5)
        # Preserve the sole rather than sampling dorsal skin from rolled feet.
        sites[f"{label}_sole"] = ids[v[ids,2] <= v[ids,2].min()+.016]
        wrist = 20+side
        hand = w[:,25+15*side:40+15*side].sum(axis=1)
        points = np.array(PALM_SITES[f"{label}_palm"])
        center = v[points].mean(axis=0)
        rest_wrist = body.rest_joints.numpy()[wrist] @ body.model_to_chair.numpy().T
        normal = np.linalg.svd(v[points] - center, full_matrices=False)[2][-1]
        normal *= np.sign(normal @ (center-rest_wrist))
        ids = np.flatnonzero((w[:,wrist]>hand)&(w[:,wrist]+hand>.5))
        signed = (v[ids]-rest_wrist)@normal
        accepted = ids[(signed>=.003)&(np.linalg.norm(v[ids]-center,axis=1)<.08)]
        sites[f"{label}_palm"] = np.unique(np.r_[points,accepted])
    for i,name in ((4,"left_knee"),(5,"right_knee"),(18,"left_elbow"),(19,"right_elbow")):
        ids = np.flatnonzero(w[:,i]>.35)
        landmark = body.rest_joints.numpy()[i] @ body.model_to_chair.numpy().T
        sites[name] = ids[np.argsort(np.linalg.norm(v[ids]-landmark,axis=1))[:16]]
    torso = np.flatnonzero(w[:,[6,9,12,13,14]].sum(axis=1)>.6)
    back_layers = np.array_split(torso[np.argsort(v[torso,2])],5)
    sites["back"] = np.concatenate([layer[np.argsort(v[layer,1])[:4]] for layer in back_layers])
    return sites
