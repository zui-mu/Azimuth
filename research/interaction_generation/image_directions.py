"""Prepare weak image directions from 133-point DWPose and the registered CAD view."""
import numpy as np


LINKS = {
    "shoulders": (5,6), "hips": (11,12),
    "left_upper_arm": (5,7), "right_upper_arm": (6,8),
    "left_forearm": (7,9), "right_forearm": (8,10),
    "left_thigh": (11,13), "right_thigh": (12,14),
    "left_shin": (13,15), "right_shin": (14,16),
    "left_foot": (15,17), "right_foot": (16,20),
}
LEG_CHAINS = ((11,13,15,17),(12,14,16,20))
NEAR_M = 1e-6


class PinholeView:
    """Project furniture metres to registered x-right/y-down image coordinates."""

    def __init__(self,camera):
        self.K = np.asarray(camera["K"],dtype=float)
        self.R = np.asarray(camera["R"],dtype=float)
        self.t = np.asarray(camera["t"],dtype=float).reshape(-1)
        if (self.K.shape != (3,3) or self.R.shape != (3,3) or self.t.shape != (3,)
                or not np.isfinite(np.r_[self.K.ravel(),self.R.ravel(),self.t]).all()
                or not np.allclose(self.K[2],[0,0,1],atol=1e-8,rtol=0)
                or min(self.K[0,0],self.K[1,1]) <= 0
                or not np.allclose(self.R @ self.R.T,np.eye(3),atol=1e-6,rtol=0)
                or np.linalg.det(self.R) <= 0):
            raise ValueError("Expected finite, registered furniture-to-camera pinhole K, R and t.")
        if np.any(np.asarray(camera.get("distortion",()),dtype=float) != 0):
            raise ValueError("The calibrated direction view requires undistorted pixels.")

    def project(self,points):
        camera = np.asarray(points) @ self.R.T + self.t
        pixels = camera @ self.K.T
        depth = camera[...,2]
        valid = depth >= NEAR_M
        return pixels[...,:2] / np.where(valid,depth,1.)[...,None], valid

    @staticmethod
    def directions(pixels,valid,start,end):
        delta = pixels[...,end,:]-pixels[...,start,:]
        length = np.linalg.norm(delta,axis=-1,keepdims=True)
        usable = (valid[...,start] & valid[...,end])[...,None] & (length>1e-8)
        return np.divide(delta,length,out=np.zeros_like(delta),where=usable)


def register_pinhole_views(view_ids, view_axes, *, view_camera=None, view_cameras=None):
    """Bind image direction spaces to individual registered cameras."""
    if (view_camera is None)==(view_cameras is None):
        raise ValueError("Provide exactly one single-view camera or a per-view camera mapping.")
    if view_camera is not None:
        if len(view_ids)!=1:
            raise ValueError("A multi-view sketch needs a camera for each view_id.")
        view_cameras = {view_ids[0]:view_camera}
    if set(view_cameras)!=set(view_ids):
        raise ValueError("Registered camera IDs must match the sketch views.")
    views = {name:PinholeView(view_cameras[name]) for name in view_ids}
    if not np.allclose(view_axes,views[view_ids[0]].R[:2],atol=1e-6,rtol=0):
        raise ValueError("Primary direction axes and pinhole extrinsics use different frames.")
    return views


def project_cad_triangles(vertices, faces, camera):
    """Project original triangles for image occlusion, clipping the camera near plane."""
    view = PinholeView(camera)
    points,valid = view.project(vertices)
    faces = np.asarray(faces)
    visible = valid[faces]
    complete = np.all(visible,axis=1)
    mixed = np.flatnonzero(np.any(visible,axis=1) & ~complete)
    triangles = [points[faces[complete]]]
    if len(mixed):
        camera_vertices = np.asarray(vertices) @ view.R.T + view.t
        for index in mixed:
            triangle = camera_vertices[faces[index]]
            visible_polygon = _clip_near(triangle,visible[index])
            image = (visible_polygon @ view.K.T)[:,:2] / visible_polygon[:,2,None]
            triangles.append(np.stack([image[[0,j,j+1]] for j in range(1,len(image)-1)]))
    return np.concatenate(triangles)


def _clip_near(triangle, visible):
    polygon = []
    for index,point in enumerate(triangle):
        previous = triangle[index-1]
        if visible[index]!=visible[index-1]:
            fraction = (NEAR_M-previous[2])/(point[2]-previous[2])
            cut = previous+fraction*(point-previous)
            cut[2] = NEAR_M
            polygon.append(cut)
        if visible[index]:
            polygon.append(point)
    return np.asarray(polygon)


def _inside_projection(point, triangles):
    corners = triangles-point
    following = np.roll(corners,-1,axis=1)
    signs = corners[...,0]*following[...,1] - corners[...,1]*following[...,0]
    area = np.abs(signs.sum(axis=1))
    return bool(np.any((area > 1e-6) & (np.all(signs>=0,axis=1) | np.all(signs<=0,axis=1))))


def dwpose_directions(xy, scores, image_size, bbox, *, cad_triangles_xy=None, view_id="main"):
    """Return confidence-weighted unit segments and explicit rejection reasons.

    A leg whose knee or ankle projects through the CAD has unverified depth
    ordering. Drop the chain conservatively. Toes may legitimately overlap
    an elevated support surface in the image.
    """
    points = np.asarray(xy,dtype=float).reshape(133,2)
    confidences = np.asarray(scores,dtype=float).reshape(133)
    width,height = np.asarray(image_size,dtype=float)
    top,bottom = np.asarray(bbox,dtype=float).reshape(4)[[1,3]]
    min_length = max(6., .02*(bottom-top))
    uncertain = set()
    if cad_triangles_xy is not None:
        triangles = np.asarray(cad_triangles_xy,dtype=float).reshape(-1,3,2)
        for chain in LEG_CHAINS:
            if any(_inside_projection(points[idx],triangles) for idx in chain[1:3]):
                uncertain.update(chain)
    kept, dropped = [], {}
    limit = np.array([width-2,height-2])
    for name,indices in LINKS.items():
        endpoints = points[list(indices)]
        confidence = float(np.min(confidences[list(indices)]))
        step = endpoints[1]-endpoints[0]
        length = np.linalg.norm(step)
        if not np.isfinite(confidence) or confidence < .55:
            dropped[name] = "low_confidence"
        elif not np.isfinite(endpoints).all() or np.any(endpoints < 1) or np.any(endpoints >= limit):
            dropped[name] = "outside_image"
        elif uncertain.intersection(indices):
            dropped[name] = "possible_cad_occlusion"
        elif length <= min_length:
            dropped[name] = "short_projection"
        else:
            kept.append(dict(segment=name,direction_xy=(step/length).tolist(),view_id=view_id,
                             visibility="visible",confidence=min(1.,confidence)))
    return kept,dropped
