"""Penalize separate contact violations in normal, doubly planted captures."""
from pathlib import Path
import sys

import torch

from azimuth.collision import TRIANGLE_TOLERANCE_M

sys.path.insert(0, str(Path(__file__).resolve().parent.with_name("joint_contact_study")))
from joint_loss import ContactViolations, _bar_slack, _seat_slack, _window_slack, reduce_violations


class BilateralContact(ContactViolations):
    """Use the existing skinned surface and separate both feet before reduction."""

    def forward(self, q, t, ids):
        if not self.planted[ids].all():
            raise ValueError("Bilateral contact requires both feet to be labeled planted.")
        vertices, _ = torch.vmap(self.surface)(q, t)
        groups = self.groups[ids]
        floor_z = self.floors[groups]
        floor = (floor_z - vertices[..., 2].amin(dim=1) - TRIANGLE_TOLERANCE_M).relu()
        left = _window_slack(vertices[:, self.left_sole, 2].amin(dim=1) - floor_z)
        right = _window_slack(vertices[:, self.right_sole, 2].amin(dim=1) - floor_z)
        have_seat = self.have_seat[groups]
        seat = _seat_slack(vertices[:, self.seat_indices], self.seat_low[groups],
                           self.seat_high[groups], self.seat_z[groups]).masked_fill(~have_seat, 0.)
        triangles = vertices[:, self.bar_faces]
        midpoints = (triangles + triangles.roll(-1, dims=2)) * .5
        samples = torch.cat((vertices, midpoints.flatten(1, 2), triangles.mean(dim=2)), dim=1)
        low, high = self.bar_boxes[groups].unbind(dim=2)
        bars = self.bar_valid[groups]
        bar = _bar_slack(samples, low, high, bars)
        present = torch.ones_like(have_seat)
        active = torch.stack((present, present, present, have_seat, bars.any(dim=1)), dim=1)
        distance = torch.stack((floor, left, right, seat, bar), dim=1)
        return reduce_violations(distance, active, "mean")
