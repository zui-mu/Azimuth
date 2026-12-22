"""Wrist supervision objectives extracted from historical wrist training."""

import torch
from torch.nn import functional as F


def total_upward(first, second):
    return first.relu() + second.relu()


def patch_fit(actual, expected, applies):
    actual = actual[applies]
    expected = expected[applies]
    center = (F.smooth_l1_loss(actual / 0.005, expected / 0.005, reduction="sum")
              / max(1, len(actual)))
    low = (-0.0001 - actual).relu() / 0.004
    high = (actual - 0.010).relu() / 0.004
    return center + 0.6 * (low.square().sum() + high.square().sum()) / max(1, len(actual))


def palm_fit(predicted, reference, decoder, mesh, asset, state):
    from azimuth.prediction.unified._core.upper_surface import mesh_lookup
    from azimuth.prediction.unified._core.wrist_decoder import height_at

    patches = mesh_lookup(mesh, decoder.patch_ids)
    actual = predicted[:, patches].mean(dim=-2)
    expected = reference[:, patches].mean(dim=-2)
    terms = []
    for i, side in enumerate(("left", "right")):
        rail = asset["armrests"][side]
        lo = actual.new_tensor([rail["x"][0], rail["y"][0]])
        hi = actual.new_tensor([rail["x"][1], rail["y"][1]])
        a, b = actual[:, i], expected[:, i]
        rail_rows = state[:, i] == 0
        ref_in = ((b[..., :2] >= lo) & (b[..., :2] <= hi)).all(dim=-1)
        xyfit = F.smooth_l1_loss(a[rail_rows, :, :2] / 0.012, b[rail_rows, :, :2] / 0.012,
                                 reduction="sum") / max(1, 6 * int(rail_rows.sum()))
        terms.append(patch_fit(a[..., 2] - rail["z"], b[..., 2] - rail["z"],
                               rail_rows[:, None] & ref_in) + 0.5 * xyfit)
        ids = mesh_lookup(mesh, getattr(decoder, f"{side}_thigh"))
        top_a = height_at(a[..., :2], predicted[:, ids])
        top_b = height_at(b[..., :2], reference[:, ids])
        overlap = top_a.isfinite() & top_b.isfinite() & (state[:, i, None] == 1)
        dz = F.smooth_l1_loss((a[..., 2][overlap] - top_a[overlap]) / 0.007,
                              (b[..., 2][overlap] - top_b[overlap]) / 0.007,
                              reduction="sum") / max(1, int(overlap.sum()))
        thigh_rows = state[:, i] == 1
        xy = F.smooth_l1_loss(a[thigh_rows, :, :2] / 0.013, b[thigh_rows, :, :2] / 0.013,
                              reduction="sum") / max(1, 6 * int(thigh_rows.sum()))
        terms.append(dz + 0.5 * xy)
    return sum(terms) / 2.
