"""Metric features computed from CAD and observed G1 inputs only."""

import numpy as np
import torch

from azimuth.body import load_pose
from ..assets.roundtrip import read_table_obj
from ..dataset.contracts import load_observation
from ..observations.keypoints import INDICES, JOINT_IDS, POINT_NAMES


NODE_WIDTH = 21
VIEW_WIDTH = 8


def closest_features(vertices, faces, joints):
    import igl

    _, face_ids, closest = igl.point_mesh_squared_distance(joints, vertices, faces)
    triangles = vertices[faces[face_ids]]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    sizes = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = sizes > 1.e-10
    return closest - joints, np.divide(normals, sizes, where=valid, out=np.zeros_like(normals)), valid


def make_features(body, observation, initial, cad, template):
    doc, packet, tri = load_observation(observation, initial, cad, template)
    return encode_features(body, doc, packet, tri, initial, cad)


def encode_features(body, doc, packet, tri, initial, cad):
    q_np, t_np = load_pose(initial)
    q, t = torch.from_numpy(q_np), torch.from_numpy(t_np)
    with torch.no_grad():
        _, fk = body(q, t, mesh=False)
    joints = fk[:22].numpy().astype(np.float64)
    verts, faces = read_table_obj(cad)
    offset, normal, surface_valid = closest_features(verts, faces, joints)
    dimensions = np.broadcast_to(np.ptp(verts, axis=0), (22, 3))
    tri_stats = np.zeros((22, 5))
    views = np.zeros((4, 22, VIEW_WIDTH))
    valid = np.zeros((4, 22), dtype=bool)
    for joint, point in zip(JOINT_IDS, POINT_NAMES, strict=True):
        row = tri[point]
        if row["point_m"] is not None:
            tri_stats[joint, :3] = np.asarray(row["point_m"]) - joints[joint]
            tri_stats[joint, 3:] = 1., len(row["support"]) / 4.
    for view, camera in enumerate(doc["cameras"]):
        k, r, shift = (np.asarray(camera[name], dtype=float) for name in ("K", "R", "t"))
        kp = packet["uv_px"][view, INDICES]
        known = packet["valid"][view, INDICES]
        xy = np.column_stack((kp, np.ones(len(kp)))) @ np.linalg.inv(k).T
        rays = xy @ r
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True).clip(1.e-8)
        cam_joints = joints[JOINT_IDS] @ r.T + shift
        known = known & (cam_joints[:, 2] > .04)
        proj = cam_joints @ k.T
        reproj = (kp - proj[:, :2] / proj[:, 2:3].clip(.04)) / [camera["width"], camera["height"]]
        encoded = np.column_stack((xy[:, :2], rays, reproj, packet["confidence"][view, INDICES]))
        views[view, JOINT_IDS] = np.where(known[:, None], encoded, 0.)
        valid[view, JOINT_IDS] = known
    nodes = np.column_stack((q_np[:22], joints, offset, normal, surface_valid, dimensions, tri_stats))
    return dict(q=q, t=t, nodes=torch.from_numpy(nodes.astype(np.float32)),
                views=torch.from_numpy(views.astype(np.float32)), valid=torch.from_numpy(valid))
