"""Frozen inference subset of geometry.py."""

from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True)
class Camera:
    id: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int

    @property
    def matrix(self):
        return self.K @ np.column_stack((self.R, self.t))

    def project(self, point):
        camera_point = self.R @ np.asarray(point, dtype=float) + self.t
        depth = float(camera_point[2])
        if abs(depth) <= 1e-12:
            return (np.full(2, np.nan), depth)
        pixel = self.K @ camera_point
        return (pixel[:2] / pixel[2], depth)

    def ray(self, pixel):
        local = np.linalg.solve(self.K, [pixel[0], pixel[1], 1.0])
        ray = self.R.T @ local
        return ray / np.linalg.norm(ray)

    def calibration(self):
        return {'id': self.id, 'image': f'overlay_{self.id}.png', 'width': self.width, 'height': self.height, 'K': self.K.tolist(), 'R': self.R.tolist(), 't': self.t.tolist(), 'distortion': [0] * 5}
