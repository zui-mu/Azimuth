"""Forward-rail buffer and valve objectives extracted from historical training."""

import torch


def strongest_norm(penalty):
    flat = penalty.flatten(1)
    if not flat.shape[1] or not len(flat):
        return flat.sum()
    strongest = flat.topk(min(8, flat.shape[1]), dim=1).values
    return 0.5 * (strongest[:, 0] + strongest.mean(dim=1)).mean()


def rail_sdf_terms(distances, margin):
    buffer = (margin - distances.clamp_min(0.0)).relu() / 0.004
    inside = (-distances).relu() / 0.003
    return strongest_norm(buffer.square()), strongest_norm(inside.square())


def valve_penalty(first, avoidance):
    return first.relu() + avoidance.norm(dim=-1)
