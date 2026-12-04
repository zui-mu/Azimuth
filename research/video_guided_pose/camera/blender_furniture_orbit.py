"""Blender worker for the calibrated furniture orbit."""

import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np

# Blender executes this file as a script, outside the Azimuth Python environment.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "code")]

from video_guided_pose.camera.blender_frames import CV, render, set_camera, setup
from video_guided_pose.camera.furniture_orbit import (
    FRAMING_MARGIN_RATIO, GROUND_PENETRATION_TOLERANCE_M, orbit_requests, read_obj_geometry,
)


def geometry_arrays(source):
    vertices, polygons = read_obj_geometry(source)
    mesh = bpy.data.meshes.new("Furniture triangulation")
    try:
        mesh.from_pydata(vertices.tolist(), [], polygons)
        if mesh.validate():
            raise ValueError("Blender validation changed the source OBJ geometry")
        mesh.calc_loop_triangles()
        faces = np.asarray([triangle.vertices[:] for triangle in mesh.loop_triangles], dtype=np.int64)
        if faces.shape != (len(mesh.loop_triangles), 3) or not len(faces):
            raise ValueError("OBJ has no renderable triangles")
        return vertices, faces
    finally:
        bpy.data.meshes.remove(mesh)


def measured_camera(scene, camera, witness, width, height):
    inverse = camera.matrix_world.inverted()
    rotation = np.array(CV @ inverse.to_3x3())
    translation = np.array(CV @ inverse.translation)
    focal = width * camera.data.lens / camera.data.sensor_width
    intrinsics = np.array([[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]])
    camera_points = witness @ rotation.T + translation
    if (camera_points[:, 2] <= camera.data.clip_start).any():
        raise ValueError("Furniture reaches the camera near plane")
    homogeneous = camera_points @ intrinsics.T
    projection = homogeneous[:, :2] / homogeneous[:, 2, None]
    ndc = np.array([tuple(world_to_camera_view(scene, camera, Vector(point))) for point in witness])
    pixels_from_blender = np.column_stack((ndc[:, 0] * width, (1 - ndc[:, 1]) * height))
    error = float(np.linalg.norm(projection - pixels_from_blender, axis=1).max())
    if error > .02 or (projection < 0).any() or (projection >= [width, height]).any():
        raise ValueError(f"Furniture framing or camera reprojection failed ({error:.5f} px)")
    return {"width": width, "height": height, "K": intrinsics.tolist(), "R": rotation.tolist(),
            "t": translation.tolist(), "distortion": [0.] * 5, "projection_max_px": error}


def run(request, output):
    width, height = request["width"], request["height"]
    vertices, faces = geometry_arrays(Path(request["mesh"]))
    used_vertices = vertices[np.unique(faces)]
    framing_height = request["framing_height_m"]
    frames, witness = orbit_requests(
        used_vertices, request["frame_count"], width, height, framing_height_m=framing_height,
    )
    framing = {
        "method": "cad_footprint_with_floor_relative_height" if framing_height > 0 else "cad_aabb",
        "requested_height_m": framing_height,
        "ground_z_m": 0.,
        "ground_penetration_tolerance_m": GROUND_PENETRATION_TOLERANCE_M,
        "image_margin_ratio": FRAMING_MARGIN_RATIO,
        "cad_min_world_m": used_vertices.min(axis=0).tolist(),
        "cad_max_world_m": used_vertices.max(axis=0).tolist(),
        "framing_min_world_m": witness.min(axis=0).tolist(),
        "framing_max_world_m": witness.max(axis=0).tolist(),
    }
    cad = output / "cad.npz"
    np.savez_compressed(cad, vertices=vertices, faces=faces)
    (output / "blender_request.json").write_text(
        json.dumps({"cad_mesh": str(cad), "width": width, "height": height,
                    "framing": framing, "frames": frames},
                   indent=2, allow_nan=False), encoding="utf-8")
    scene, camera, _ = setup(cad, True)
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.fps = request["fps"]
    camera.data.clip_end = max(camera.data.clip_end, 2 * max(
        np.linalg.norm(witness - row["center"], axis=1).max() for row in frames))
    measured = []
    for row in frames:
        set_camera(camera, row["center"], Matrix(row["R"]))
        calibration = measured_camera(scene, camera, witness, width, height)
        measured.append({"id": row["id"], **calibration})
    for row in frames:
        set_camera(camera, row["center"], Matrix(row["R"]))
        render(scene, output / "empty_frames" / f"{row['id']}.png")
    receipt = {"frames": measured, "blender_version": bpy.app.version_string, "framing": framing}
    (output / "blender_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    print(f"RESULT calibrated_frames={len(measured)}")


if __name__ == "__main__":
    filename, destination = map(Path, sys.argv[sys.argv.index("--") + 1:])
    try:
        run(json.loads(filename.read_text(encoding="utf-8")), destination)
    except ValueError as error:
        (destination / "blender_receipt.json").write_text(
            json.dumps({"input_error": str(error)}), encoding="utf-8",
        )
        raise
