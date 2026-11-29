"""Synthetic mask provider for the frozen EXP2 render jobs."""

from itertools import product

import numpy as np

from .batch_conditions import _raster


_CUBE = np.asarray(tuple(product((-.5, .5), repeat=3)))
_CUBE_FACES = np.asarray([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7],
                          [0, 4, 1], [1, 4, 5], [2, 3, 6], [3, 7, 6],
                          [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]])


def _depth(vertices, faces, camera):
    k, r, t = (np.asarray(camera[field]) for field in ("K", "R", "t"))
    if k[0, 0] != k[1, 1] or k[0, 1] or any(camera.get("distortion", [])):
        raise ValueError("Archived mask replay requires the zero-skew square-pixel pinhole.")
    eye = -r.T @ t
    return _raster(vertices, faces, (camera["width"], camera["height"]),
                   (k, r, eye, eye, 0., None))[1]


def render_observation(vertices, faces, body_vertices, body_faces, camera, panel=None):
    """Generate visible CAD and foreground exclusion in the archived RGB pixel frame.

    The renderer may know the scene camera and meshes. It exports only binary
    masks to the registration stage, like a segmentation system would.
    """
    furniture = _depth(vertices, faces, camera)
    foreground = _depth(body_vertices, body_faces, camera)
    if panel is not None:
        sizes = [panel["width_m"], panel["height_m"], .036]
        vv = (_CUBE * sizes) @ np.asarray(camera["R"]) + panel["center_m"]
        screen = _depth(vv, _CUBE_FACES, camera)
        foreground = np.where((screen > 0) & ((foreground == 0) | (screen < foreground)),
                              screen, foreground)
    amodal = furniture > 0
    occluded = (foreground > 0) & (~amodal | (foreground < furniture))
    return dict(visible=amodal & ~occluded, occluded=occluded, amodal=amodal)
