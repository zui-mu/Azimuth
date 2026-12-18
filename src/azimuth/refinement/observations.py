"""Image observation evidence and robust reprojection scores for refinement."""

from dataclasses import dataclass

import torch

from azimuth.camera.projection import project_joints


ARM = (16, 17, 18, 19, 20, 21)
LEG = (4, 5, 7, 8, 10, 11)


@dataclass
class Observations:
    camera: torch.Tensor
    ids: tuple
    pixels: torch.Tensor
    weights: torch.Tensor

    def error(self, joints):
        projection, _ = project_joints(joints[None, list(self.ids)], self.camera[None])
        return (projection[0] - self.pixels) * self.pixels.new_tensor([192., 144.])


def image_evidence(tokens, joints):
    items = []
    for start, count, ids in ((0, 6, ARM), (1186, 10, LEG)):
        points = (tokens[:, start+1152:start+1152+2*count].reshape(3, count, 2) + 1.) / 2.
        confidence = tokens[:, start+1152+2*count:start+1152+3*count]
        camera = tokens[:, start+1152+3*count:start+1152+3*count+16]
        expected, depth = project_joints(joints[None, list(ids)], camera[None])
        points = points[:, :6]
        displacement = (expected[0] - points).norm(dim=-1)
        valid = ((confidence[:, :6] >= .4) & (depth[0] > .05) & (displacement <= .09)
                 & ((points >= 0) & (points <= 1)).all(-1))
        items.append(Observations(camera, ids, points, confidence[:, :6] * valid))
    return items


def image_scores(observations, joints):
    weight = sum(o.weights.sum() for o in observations).clamp_min(1.)
    errors = [(o.error(joints).norm(dim=-1), o.weights) for o in observations]
    robust = sum(((torch.sqrt(1 + (e / 4.).square()) - 1.) * w).sum() for e, w in errors) / weight
    mean_px = sum((e * w).sum() for e, w in errors) / weight
    return robust, mean_px
