"""Second-palm ceiling objective extracted from historical rail training."""

import torch
from torch.nn import functional as F


def second_patch_ceiling(centers, low, high, surface_z, ceiling):
    xy = centers[..., :2]
    outside = torch.maximum(xy.new_tensor(low) - xy, xy - xy.new_tensor(high)).amax(dim=-1)
    covered = outside <= 0
    gaps = centers[..., 2] - surface_z
    indices = gaps.masked_fill(~covered, float("inf")).argsort(dim=-1)[..., 1:2]
    enough = covered.sum(dim=-1) >= 2
    second = gaps.gather(-1, indices).squeeze(-1)[enough]
    second_edge = outside.gather(-1, indices).squeeze(-1)[enough]
    excess = ((second - ceiling) / 0.004).relu().square()
    edge_weight = 1. + 0.10 * F.softplus(second_edge / 0.003)
    return (excess * edge_weight).sum() / max(1, int(enough.sum()))


def rail_palm_ceiling(predicted, decoder, mesh, asset, state, ceiling):
    from azimuth.prediction.unified._core.upper_surface import mesh_lookup

    patches = predicted[:, mesh_lookup(mesh, decoder.patch_ids)].mean(dim=-2)
    terms = []
    for side_index, side in enumerate(("left", "right")):
        rail = asset["armrests"][side]
        low = (rail["x"][0], rail["y"][0])
        high = (rail["x"][1], rail["y"][1])
        centers = patches[state[:, side_index] == 0, side_index]
        terms.append(second_patch_ceiling(centers, low, high, rail["z"], ceiling))
    return sum(terms) / 2.
