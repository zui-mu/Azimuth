"""Frozen inference subset of hand_geometry.py."""

import numpy as np

from .measure_thigh_contact import nearest

class HandGeometry:

    def __init__(self, face, weights, regions):
        self.face = face
        self.regions = regions
        self.thigh = {}
        self.hand = {}
        for idx, side in enumerate(('left', 'right')):
            legweight = weights[:, [1 + idx, 4 + idx]].sum(1)
            self.thigh[side] = face[(legweight[face] > 0.35).all(1)]
            columns = [20 + idx, *range(25 + 15 * idx, 40 + 15 * idx)]
            self.hand[side] = np.flatnonzero(weights[:, columns].sum(1) > 0.5)
