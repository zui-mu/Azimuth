"""Sole heights and geometric optimizer objective terms."""

import torch


MARGIN_M = 0.00035


def sole_heights(mesh, vertices):
    return torch.stack([torch.minimum(
        vertices.index_select(1, getattr(mesh, f'{side}_heel'))[..., 2].amin(1),
        vertices.index_select(1, getattr(mesh, f'{side}_forefoot'))[..., 2].amin(1)) - mesh.floor_z
        for side in ('left', 'right')], 1)


def optimize_loss(mesh, vertices, fitted, joints, source_heights, low, high, obs, image_scores):
    points = vertices[:, None, :]
    depth = torch.minimum(points - low, high - points).amin(-1).amax(0)
    penetration = (depth + MARGIN_M).relu().square().sum()
    floor = (mesh.floor_z + MARGIN_M - vertices[:, 2].amin()).relu().square()
    prior = ((fitted[:22] - joints[:22]) / .004).square().sum(-1).mean()
    sole = ((sole_heights(mesh, vertices[None])[0] - source_heights) / .003).square().mean()
    image, _ = image_scores(obs, fitted)
    return prior + .4 * sole + .8 * image + 40e6 * (floor + penetration)
