"""Headless Blender 5.x worker for Course-4 interaction scene export and verification."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

JOINT_NAMES = (
    "pelvis", "hip.L", "hip.R", "spine1", "knee.L", "knee.R", "spine2", "ankle.L", "ankle.R",
    "spine3", "foot.L", "foot.R", "neck", "collar.L", "collar.R", "head", "shoulder.L", "shoulder.R",
    "elbow.L", "elbow.R", "wrist.L", "wrist.R", "jaw", "eye.L", "eye.R", "index1.L", "index2.L",
    "index3.L", "middle1.L", "middle2.L", "middle3.L", "pinky1.L", "pinky2.L", "pinky3.L",
    "ring1.L", "ring2.L", "ring3.L", "thumb1.L", "thumb2.L", "thumb3.L", "index1.R", "index2.R",
    "index3.R", "middle1.R", "middle2.R", "middle3.R", "pinky1.R", "pinky2.R", "pinky3.R",
    "ring1.R", "ring2.R", "ring3.R", "thumb1.R", "thumb2.R", "thumb3.R",
)
AXIS = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
SOURCE_RIG = "SMPL-X skeleton"
SOURCE_SKIN = "SMPL-X neutral | seated"
BASE_CORRECTIVE = "SMPL-X corrective offsets | seated reference"
ROTATION_ENTRIES = (
    "1-2*(y*y+z*z)/n", "2*(x*y-w*z)/n", "2*(x*z+w*y)/n",
    "2*(x*y+w*z)/n", "1-2*(x*x+z*z)/n", "2*(y*z-w*x)/n",
    "2*(x*z-w*y)/n", "2*(y*z+w*x)/n", "1-2*(x*x+y*y)/n",
)
QUATERNION_NORM = "max(w*w+x*x+y*y+z*z,1e-12)"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def axis_angle_to_matrix(angles):
    angles = np.asarray(angles, dtype=np.float64)
    x, y, z = angles[..., 0], angles[..., 1], angles[..., 2]
    zero = np.zeros_like(x)
    skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*angles.shape[:-1], 3, 3)
    theta = np.linalg.norm(angles, axis=-1, keepdims=True)[..., None]
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    sine = np.where(small, 1.0 - theta ** 2 / 6.0, np.sin(safe) / safe)
    cos_term = np.where(small, 0.5 - theta ** 2 / 24.0, (1.0 - np.cos(safe)) / (safe ** 2))
    identity = np.broadcast_to(np.eye(3), skew.shape)
    return identity + sine * skew + cos_term * (skew @ skew)


def parse_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "v":
            vertices.append([float(v) for v in parts[1:4]])
        elif parts[0] == "f":
            faces.append([int(v.split("/")[0]) - 1 for v in parts[1:]])
    return np.asarray(vertices, dtype=float), faces


def new_collection(name, parent=None):
    collection = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(collection)
    return collection


def move_to_collection(obj, collection):
    for owner in list(obj.users_collection):
        owner.objects.unlink(obj)
    collection.objects.link(obj)


def _clean_shape_keys(skin):
    keys = skin.data.shape_keys
    if keys is None:
        raise ValueError("Bound rig skin lacks corrective shape keys")
    if tuple(keys.key_blocks.keys())[:2] != ("Basis", BASE_CORRECTIVE):
        raise ValueError("Unexpected base corrective shape keys")
    for block in list(keys.key_blocks):
        if block.name in ("Basis", BASE_CORRECTIVE):
            continue
        block.driver_remove("value")
        skin.shape_key_remove(block)


def add_correctives(rig, skin, template_path, editable_bones):
    with np.load(template_path, allow_pickle=False) as source:
        posedirs = source["posedirs"].reshape(len(skin.data.vertices), 3, -1)
    count = len(skin.data.vertices)
    basis_coords = np.empty(3 * count, dtype=np.float32)
    skin.data.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis_coords)
    for bone in editable_bones:
        joint_index = JOINT_NAMES.index(bone)
        pose_bone = rig.pose.bones[bone]
        ref = np.array(pose_bone.rotation_quaternion.to_matrix())
        to_rig = np.array(pose_bone.bone.matrix_local.to_3x3())
        from_native = to_rig.T @ AXIS
        native_basis = posedirs[:, :, 9 * (joint_index - 1):9 * joint_index]
        for index, term in enumerate(ROTATION_ENTRIES):
            axis = np.zeros((3, 3))
            axis.flat[index] = 1.0
            native = from_native.T @ axis @ from_native
            delta = (native_basis @ native.ravel()) @ AXIS.T
            key = skin.shape_key_add(name=f"COURSE {bone} {index}", from_mix=False)
            key.slider_min, key.slider_max = -2.0, 2.0
            key.data.foreach_set("co", (basis_coords + delta.astype(np.float32).ravel()))
            driver = key.driver_add("value").driver
            driver.type = "SCRIPTED"
            for channel, name in enumerate("wxyz"):
                variable = driver.variables.new()
                variable.name = name
                variable.type = "SINGLE_PROP"
                target = variable.targets[0]
                target.id = rig
                target.data_path = f"{pose_bone.path_from_id()}.rotation_quaternion[{channel}]"
            driver.expression = f"({term.replace('/n', f'/({QUATERNION_NORM})')})-({ref.flat[index]:.16g})"
            if not driver.is_simple_expression:
                raise ValueError(f"Unsafe corrective driver expression for {bone}")


def setup_human(source_rig, source_skin, template_path, pose, translation, editable_bones,
                stage, collection, template_faces):
    rig = source_rig.copy()
    rig.data = source_rig.data.copy()
    rig.name = f"{stage}_Armature"
    rig.data.name = f"{stage}_ArmatureData"
    skin = source_skin.copy()
    skin.data = source_skin.data.copy()
    skin.name = f"{stage}_BodyMesh"
    skin.data.name = f"{stage}_SkinData"
    collection.objects.link(rig)
    collection.objects.link(skin)
    skin.parent = rig
    skin.matrix_parent_inverse = source_skin.matrix_parent_inverse.copy()
    if skin.modifiers:
        for modifier in skin.modifiers:
            if modifier.type == "ARMATURE":
                modifier.object = rig
    _clean_shape_keys(skin)
    rotations = axis_angle_to_matrix(pose)
    for name, native in zip(JOINT_NAMES, rotations, strict=True):
        bone = rig.pose.bones[name]
        rest = np.array(bone.bone.matrix_local.to_3x3())
        blender = rest.T @ AXIS @ native @ AXIS.T @ rest
        bone.rotation_mode = "QUATERNION"
        bone.matrix_basis = Matrix(blender.tolist()).to_4x4()
    rig.matrix_world = Matrix.Translation((AXIS @ translation).tolist())
    count = len(skin.data.vertices)
    with np.load(template_path, allow_pickle=False) as template:
        basis = template["posedirs"].reshape(count * 3, -1)
        if not np.array_equal(np.array([tuple(p.vertices) for p in skin.data.polygons]), template["f"]):
            raise ValueError("Template and bound skin topology disagree")
        identity = np.eye(3)
        offsets = (basis @ (rotations[1:] - identity).ravel()).reshape(count, 3) @ AXIS.T
    if not np.array_equal(np.array([tuple(p.vertices) for p in skin.data.polygons]), template_faces):
        raise ValueError("Skin topology differs from result faces")
    neutral = np.empty(count * 3, dtype=np.float32)
    skin.data.shape_keys.key_blocks["Basis"].data.foreach_get("co", neutral)
    corrective = skin.data.shape_keys.key_blocks[BASE_CORRECTIVE]
    corrective.data.foreach_set("co", neutral + offsets.astype(np.float32).ravel())
    corrective.value = 1.0
    bpy.context.view_layer.update()
    add_correctives(rig, skin, template_path, editable_bones)
    bpy.context.view_layer.update()
    return rig, skin


def make_material(name, color, roughness=0.55, metallic=0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def add_mesh_object(name, vertices, faces, collection, material):
    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata([tuple(v) for v in vertices], [], faces)
    if mesh.validate():
        raise ValueError(f"Blender changed mesh geometry: {name}")
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def look_at_rotation(origin, target):
    forward = (np.asarray(target, float) - np.asarray(origin, float))
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, -down, -forward), axis=1)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = origin
    return Matrix(matrix.tolist())


def make_camera(name, collection, location, target, lens=50.0, sensor=36.0):
    data = bpy.data.cameras.new(name + "Data")
    data.type = "PERSP"
    data.lens = lens
    data.sensor_width = sensor
    data.sensor_fit = "HORIZONTAL"
    data.clip_start = 0.02
    data.clip_end = 100.0
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.matrix_world = look_at_rotation(location, target)
    return obj


def make_calibrated_camera(name, collection, cam):
    K = np.asarray(cam["K"], dtype=float)
    R = np.asarray(cam["R"], dtype=float)
    t = np.asarray(cam["t"], dtype=float)
    width, height = int(cam["width"]), int(cam["height"])
    center = -R.T @ t
    rotation = R.T @ np.diag([1.0, -1.0, -1.0])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = center
    data = bpy.data.cameras.new(name + "Data")
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = float(K[0, 0] * data.sensor_width / width)
    if abs(float(K[0, 0] - K[1, 1])) > 1e-4:
        raise ValueError("Blender calibrated camera requires square pixels fx==fy")
    data.shift_x = float((K[0, 2] - width / 2.0) / width)
    data.shift_y = float((height / 2.0 - K[1, 2]) / width)
    data.clip_start = 0.02
    data.clip_end = 100.0
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.matrix_world = Matrix(matrix.tolist())
    obj["calibration_image"] = cam.get("image", "")
    obj["resolution_x"] = width
    obj["resolution_y"] = height
    return obj


def add_lights(collection):
    world = bpy.data.worlds.get("AzimuthWorld") or bpy.data.worlds.new("AzimuthWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.38, 0.42, 0.48, 1.0)
        background.inputs["Strength"].default_value = 0.30
    for name, location, energy, size, color in (
        ("Key_Light", (1.6, 1.8, 2.1), 55.0, 2.0, (1.0, 0.95, 0.88)),
        ("Fill_Light", (-1.7, 1.1, 1.3), 22.0, 2.4, (0.85, 0.92, 1.0)),
        ("Rim_Light", (0.3, -1.9, 1.7), 35.0, 1.8, (0.95, 0.97, 1.0)),
    ):
        data = bpy.data.lights.new(name + "Data", type="AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        data.color = color
        obj = bpy.data.objects.new(name, data)
        collection.objects.link(obj)
        obj.matrix_world = look_at_rotation(location, (0.0, 0.0, 0.1))


def fmt_bounds(arrays, furniture_vertices):
    points = [np.asarray(furniture_vertices, float), np.asarray(arrays["v1_vertices"], float),
              np.asarray(arrays["refined_vertices"], float), np.asarray(arrays["v1_joints"], float),
              np.asarray(arrays["refined_joints"], float)]
    all_points = np.concatenate(points, axis=0)
    return all_points.min(axis=0), all_points.max(axis=0)


def presentation_camera(center, radius, direction, lens=50.0, name="Presentation_Camera"):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    fov_v = 2.0 * math.atan((36.0 * 9.0 / 16.0) / (2.0 * lens))
    distance = radius / math.sin(fov_v / 2.0) * 0.98
    return center + direction * distance


def render_view(scene, camera, visible_collection, path, human_initial, human_refined, width=1280, height=720):
    scene.camera = camera
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    human_initial.hide_render = visible_collection != "initial"
    human_refined.hide_render = visible_collection != "refined"
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
    human_initial.hide_render = True
    human_refined.hide_render = False


def set_skin_transparency(skin, alpha):
    for material in skin.data.materials:
        if material is None or not material.use_nodes:
            continue
        bsdf = material.node_tree.nodes.get("Principled BSDF")
        if bsdf is None:
            continue
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = "DITHERED" if alpha < 1.0 else "DITHERED"


def add_skeleton_overlay(rig, collection, color):
    material = bpy.data.materials.new("SkeletonOverlayMaterial")
    material.use_nodes = False
    material.diffuse_color = (*color, 1.0)
    node_material = bpy.data.materials.new("SkeletonOverlayEmission")
    node_material.use_nodes = True
    nodes = node_material.node_tree.nodes
    for node in list(nodes):
        nodes.remove(node)
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*color, 1.0)
    emission.inputs["Strength"].default_value = 4.0
    output = nodes.new("ShaderNodeOutputMaterial")
    node_material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    for name in JOINT_NAMES:
        bone = rig.pose.bones[name]
        parent = bone.parent
        start = rig.matrix_world @ (parent.tail if parent else bone.head)
        end = rig.matrix_world @ bone.head
        curve = bpy.data.curves.new(name + "_bone_curve", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = 0.012
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        spline.points[0].co = (*start, 1.0)
        spline.points[1].co = (*end, 1.0)
        obj = bpy.data.objects.new("Bone_" + name, curve)
        obj.data.materials.append(node_material)
        collection.objects.link(obj)
    return collection


def setup_camera_projection(config, scene, camera_objects, output):
    from bpy_extras.object_utils import world_to_camera_view
    report = {}
    worst = 0.0
    for cam_cfg in config["cameras"]:
        cam_obj = camera_objects[cam_cfg["id"]]
        width, height = int(cam_cfg["width"]), int(cam_cfg["height"])
        scene.camera = cam_obj
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100
        bpy.context.view_layer.update()
        errors = []
        for point, expected in config["expected_projections"][cam_cfg["id"]]:
            co = world_to_camera_view(scene, cam_obj, Vector(tuple(point)))
            got = np.array([co.x * width, (1.0 - co.y) * height])
            errors.append(float(np.linalg.norm(got - np.asarray(expected, float))))
        max_err = max(errors) if errors else None
        mean_err = float(np.mean(errors)) if errors else None
        report[cam_cfg["id"]] = {"samples": len(errors), "max_px": max_err, "mean_px": mean_err}
        if max_err is not None:
            worst = max(worst, max_err)
    report["max_px"] = worst
    report["threshold_px"] = 0.5
    report["passed"] = worst <= 0.5
    write_json(output / "camera_projection.json", report)
    if not report["passed"]:
        raise ValueError(f"Blender camera projection error {worst:.4f} px exceeds 0.5 px")


def export_scene(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for path, sha_key in ((config["source_rig"], "source_rig_sha256"),
                          (config["template"], "template_sha256")):
        if file_sha(path) != config[sha_key]:
            raise ValueError(f"Input SHA-256 mismatch before Blender export: {path}")
    result_path = config["result_npz"]
    with np.load(result_path, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    if arrays["faces"].shape != (20908, 3) or arrays["v1_vertices"].shape != (10475, 3):
        raise ValueError("Unexpected result archive shapes")
    bpy.ops.wm.open_mainfile(filepath=config["source_rig"], load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    source_rig = scene.objects.get(SOURCE_RIG)
    source_skin = scene.objects.get(SOURCE_SKIN)
    if source_rig is None or source_skin is None:
        raise ValueError("Authoring rig blend lacks expected SMPL-X armature/skin")
    if len(source_rig.data.bones) != 55 or len(source_skin.data.vertices) != 10475 or len(source_skin.data.polygons) != 20908:
        raise ValueError("Authoring rig has unexpected bone/vertex/triangle counts")
    if not any(mod.type == "ARMATURE" and mod.object == source_rig for mod in source_skin.modifiers):
        raise ValueError("Authoring rig skin lacks Armature modifier")
    if set(source_rig.data.bones.keys()) != set(JOINT_NAMES):
        raise ValueError("Authoring rig bone names differ from SMPL-X 55-joint registry")

    furniture_collection = new_collection("Furniture")
    initial_collection = new_collection("Human_Initial")
    refined_collection = new_collection("Human_Refined")
    cameras_collection = new_collection("Cameras")
    env_collection = new_collection("Environment")
    ground_collection = new_collection("Ground", env_collection)
    lighting_collection = new_collection("Lighting", env_collection)
    diagnostics_collection = new_collection("Diagnostics")
    diagnostics_collection.hide_render = True
    diagnostics_collection.hide_viewport = True

    editable_bones = list(config.get("editable_bones", ["elbow.L"]))
    template_faces = np.array([tuple(f) for f in arrays["faces"]], dtype=np.int64)
    initial_rig, initial_skin = setup_human(
        source_rig, source_skin, config["template"], arrays["v1_pose"], arrays["v1_translation"],
        editable_bones, "Initial", initial_collection, template_faces)
    refined_rig, refined_skin = setup_human(
        source_rig, source_skin, config["template"], arrays["refined_pose"], arrays["refined_translation"],
        editable_bones, "Refined", refined_collection, template_faces)
    for obj in list(source_skin.users_collection):
        obj.objects.unlink(source_skin)
    for obj in list(source_rig.users_collection):
        obj.objects.unlink(source_rig)
    bpy.data.objects.remove(source_skin, do_unlink=True)
    bpy.data.objects.remove(source_rig, do_unlink=True)

    furniture_vertices, furniture_faces = parse_obj(config["furniture_obj"])
    wood = make_material("FurnitureWood", (0.26, 0.14, 0.075), roughness=0.52)
    furniture = add_mesh_object("Armchair_High", furniture_vertices, furniture_faces,
                                furniture_collection, wood)
    furniture["source_obj_sha256"] = config["furniture_obj_sha256"]
    furniture["component_count"] = 18

    floor_z = float(config["furniture"]["floor_z"])
    ground_vertices = [[-2.0, -2.0, floor_z], [2.0, -2.0, floor_z],
                       [2.0, 2.0, floor_z], [-2.0, 2.0, floor_z]]
    ground = add_mesh_object("Ground", ground_vertices, [[0, 1, 2, 3]], ground_collection,
                             make_material("GroundMaterial", (0.42, 0.44, 0.48), roughness=0.86))
    ground["floor_z_m"] = floor_z
    scene["azimuth_floor_z_m"] = floor_z
    scene["azimuth_units"] = "metres"
    add_lights(lighting_collection)

    body_initial_mat = make_material("HumanInitialMaterial", (0.42, 0.48, 0.58), roughness=0.68)
    body_refined_mat = make_material("HumanRefinedMaterial", (0.62, 0.54, 0.44), roughness=0.64)
    initial_skin.data.materials.clear()
    initial_skin.data.materials.append(body_initial_mat)
    refined_skin.data.materials.clear()
    refined_skin.data.materials.append(body_refined_mat)
    initial_collection.hide_render = True
    initial_collection.hide_viewport = True
    refined_collection.hide_render = False
    refined_collection.hide_viewport = False

    camera_objects = {}
    for cam in config["cameras"]:
        name = "Camera_" + cam["id"]
        camera_objects[cam["id"]] = make_calibrated_camera(name, cameras_collection, cam)
    setup_camera_projection(config, scene, camera_objects, output)

    lo, hi = fmt_bounds(arrays, furniture_vertices)
    center = (lo + hi) / 2.0
    radius = float(np.linalg.norm(hi - lo) / 2.0)
    directions = {
        "Presentation_Camera": np.array([0.75, 1.55, 0.70]),
        "Front_Camera": np.array([0.0, 2.0, 0.22]),
        "Side_Camera": np.array([2.0, 0.0, 0.25]),
        "Oblique_Camera": np.array([1.2, 1.7, 0.65]),
    }
    for name, direction in directions.items():
        location = presentation_camera(center, radius, direction,
                                       lens=45.0 if name == "Presentation_Camera" else 55.0)
        camera_objects[name] = make_camera(name, cameras_collection, location, center,
                                           lens=45.0 if name == "Presentation_Camera" else 55.0)
    wrist_center = np.asarray(arrays["refined_joints"], float)[[20, 21]].mean(axis=0)
    wrist_center = np.array([0.0, wrist_center[1], 0.26])
    camera_objects["Hand_Closeup_Camera"] = make_camera(
        "Hand_Closeup_Camera", cameras_collection, wrist_center + np.array([0.55, 0.85, 0.35]),
        wrist_center, lens=75.0)
    foot_center = np.asarray(arrays["refined_joints"], float)[[7, 8, 10, 11]].mean(axis=0)
    foot_center = np.array([0.0, foot_center[1] + 0.05, floor_z + 0.10])
    camera_objects["Foot_Closeup_Camera"] = make_camera(
        "Foot_Closeup_Camera", cameras_collection, foot_center + np.array([0.8, 1.0, 0.28]),
        foot_center, lens=75.0)

    # Diagnostics markers (hidden by default)
    for label, point in (("left_wrist", arrays["refined_joints"][20]),
                         ("right_wrist", arrays["refined_joints"][21]),
                         ("left_foot", arrays["refined_joints"][10]),
                         ("right_foot", arrays["refined_joints"][11])):
        empty = bpy.data.objects.new("Diagnostic_" + label, None)
        empty.empty_display_type = "SPHERE"
        empty.empty_display_size = 0.012
        empty.location = tuple(float(v) for v in point)
        diagnostics_collection.objects.link(empty)

    # Render setup.
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [
        item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    ] else ("BLENDER_EEVEE" if "BLENDER_EEVEE" in [
        item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    ] else "BLENDER_WORKBENCH")
    try:
        scene.eevee.taa_render_samples = 16
    except Exception:
        pass
    scene.render.film_transparent = False
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        try:
            scene.view_settings.view_transform = "Standard"
        except Exception:
            pass
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100

    blend_path = output / config.get("blend_name", "interaction.blend")
    if blend_path.exists():
        raise FileExistsError(blend_path)
    bpy.context.preferences.filepaths.save_version = 0
    scene.camera = camera_objects["Presentation_Camera"]
    # Initial and refined previews share the same presentation camera/lighting/composition.
    render_view(scene, camera_objects["Presentation_Camera"], "initial",
                output / "preview_initial.png", initial_collection, refined_collection)
    render_view(scene, camera_objects["Presentation_Camera"], "refined",
                output / "preview_refined.png", initial_collection, refined_collection)
    # Extra views for fresh_rest.
    extras = {}
    if config.get("render_extra"):
        for tag, cam_name in (("front", "Front_Camera"), ("side", "Side_Camera"),
                              ("oblique", "Oblique_Camera"),
                              ("hand_closeup", "Hand_Closeup_Camera"),
                              ("foot_closeup", "Foot_Closeup_Camera")):
            path = output / f"preview_{tag}.png"
            render_view(scene, camera_objects[cam_name], "refined", path,
                        initial_collection, refined_collection)
            extras[tag] = path.name
        overlay_collection = add_skeleton_overlay(refined_rig, diagnostics_collection, (1.0, 0.55, 0.10))
        diagnostics_collection.hide_render = False
        diagnostics_collection.hide_viewport = False
        overlay_collection.hide_render = False
        set_skin_transparency(refined_skin, 0.22)
        overlay_path = output / "preview_rig_overlay.png"
        render_view(scene, camera_objects["Presentation_Camera"], "refined", overlay_path,
                    initial_collection, refined_collection)
        set_skin_transparency(refined_skin, 1.0)
        overlay_collection.hide_render = True
        diagnostics_collection.hide_render = True
        diagnostics_collection.hide_viewport = True
        extras["rig_overlay"] = overlay_path.name
    # Restore default visibility.
    initial_collection.hide_render = True
    initial_collection.hide_viewport = True
    refined_collection.hide_render = False
    refined_collection.hide_viewport = False
    scene.camera = camera_objects["Presentation_Camera"]
    scene.render.filepath = ""
    initial_rig["stage"] = "initial"
    refined_rig["stage"] = "refined"
    scene["azimuth_default_human"] = "Human_Refined"
    scene["azimuth_initial_hidden"] = True
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    receipt = {
        "status": "exported",
        "blender_version": bpy.app.version_string,
        "blend": blend_path.name,
        "blend_sha256": file_sha(blend_path),
        "blend_bytes": blend_path.stat().st_size,
        "scene_units": {"system": scene.unit_settings.system, "scale_length": scene.unit_settings.scale_length},
        "floor_z_m": floor_z,
        "furniture": {"name": furniture.name, "vertices": len(furniture_vertices),
                      "quad_faces": len(furniture_faces),
                      "bounds_min": furniture_vertices.min(0).tolist(),
                      "bounds_max": furniture_vertices.max(0).tolist()},
        "collections": [initial_collection.name, refined_collection.name, furniture_collection.name,
                        cameras_collection.name, env_collection.name, diagnostics_collection.name],
        "initial_collection_hidden_by_default": True,
        "default_human": "Human_Refined",
        "cameras": [cam["id"] for cam in config["cameras"]],
        "presentation_cameras": list(camera_objects),
        "previews": ["preview_initial.png", "preview_refined.png", *extras.values()],
        "extra_previews": extras,
        "editable_bones": editable_bones,
        "rest_bases": {
            "initial": {bone: np.array(initial_rig.data.bones[bone].matrix_local.to_3x3()).tolist()
                        for bone in editable_bones},
            "refined": {bone: np.array(refined_rig.data.bones[bone].matrix_local.to_3x3()).tolist()
                        for bone in editable_bones},
        },
        "driven_correctives": {stage: 9 * len(editable_bones) for stage in ("initial", "refined")},
        "source_rig_sha256": config["source_rig_sha256"],
        "template_sha256": config["template_sha256"],
    }
    write_json(output / "export_receipt.json", receipt)


def measure_human(rig, skin):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    skeleton = rig.evaluated_get(graph)
    instance = skin.evaluated_get(graph)
    mesh = instance.to_mesh()
    try:
        coords = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        world = np.array(instance.matrix_world)
        points = coords.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    finally:
        instance.to_mesh_clear()
    joints = np.array([list(skeleton.matrix_world @ skeleton.pose.bones[name].head) for name in JOINT_NAMES])
    return {"vertices": points, "joints": joints, "root": np.array(skeleton.matrix_world)}


def get_human_objects(scene, stage):
    rig = scene.objects.get(f"{stage.capitalize()}_Armature")
    skin = scene.objects.get(f"{stage.capitalize()}_BodyMesh")
    if rig is None or skin is None:
        raise ValueError(f"Missing {stage} armature or mesh")
    return rig, skin


def verify_scene(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    blend = Path(config["blend"])
    if file_sha(blend) != config["blend_sha256"]:
        raise ValueError("Blend SHA-256 differs before readback")
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    if scene.unit_settings.system != "METRIC" or abs(scene.unit_settings.scale_length - 1.0) > 1e-9:
        raise ValueError("Expected metric scale 1 Blender unit = 1 metre")
    initial_rig, initial_skin = get_human_objects(scene, "initial")
    refined_rig, refined_skin = get_human_objects(scene, "refined")
    furniture = scene.objects.get("Armchair_High")
    ground = scene.objects.get("Ground")
    if furniture is None or ground is None:
        raise ValueError("Missing furniture or ground object")
    initial_collection = bpy.data.collections["Human_Initial"]
    stored_hide_render, stored_hide_viewport = initial_collection.hide_render, initial_collection.hide_viewport
    # Hidden collections are not evaluated by the depsgraph; unhide temporarily for readback only.
    initial_collection.hide_render = False
    initial_collection.hide_viewport = False
    bpy.context.view_layer.update()
    stats = {"blender_version": bpy.app.version_string, "scene_units": scene.unit_settings.system,
             "floor_z_m": float(scene.get("azimuth_floor_z_m", 0.0)),
             "furniture_vertices": len(furniture.data.vertices),
             "furniture_polygons": len(furniture.data.polygons),
             "collections": {c.name: {"hide_render": c.hide_render, "hide_viewport": c.hide_viewport,
                                      "objects": [o.name for o in c.objects]}
                             for c in bpy.data.collections},
             "default_human": scene.get("azimuth_default_human"),
             "humans": {}}
    arrays = {}
    for stage in ("initial", "refined"):
        rig, skin = (initial_rig, initial_skin) if stage == "initial" else (refined_rig, refined_skin)
        measurement = measure_human(rig, skin)
        for key in ("vertices", "joints", "root"):
            arrays[f"{stage}_{key}"] = measurement[key]
        stats["humans"][stage] = {
            "rig": rig.name, "mesh": skin.name,
            "bone_count": len(rig.data.bones),
            "pose_bone_count": len(rig.pose.bones),
            "parents": [rig.data.bones[name].parent.name if rig.data.bones[name].parent else None
                        for name in JOINT_NAMES],
            "vertices": len(skin.data.vertices),
            "triangles": len(skin.data.polygons),
            "vertex_groups": len(skin.vertex_groups),
            "armature_modifier": any(m.type == "ARMATURE" and m.object == rig for m in skin.modifiers),
            "shape_keys": [k.name for k in skin.data.shape_keys.key_blocks][:14],
            "shape_key_count": len(skin.data.shape_keys.key_blocks),
            "driven_correctives": sum(1 for f in (skin.data.shape_keys.animation_data.drivers
                                                  if skin.data.shape_keys.animation_data else [])
                                      if f.driver.is_simple_expression),
            "root_matrix": np.array(rig.matrix_world).tolist(),
            "hide_render": skin.hide_render,
        }
    furniture_points = np.array([list(furniture.matrix_world @ v.co) for v in furniture.data.vertices])
    arrays["furniture_vertices"] = furniture_points
    arrays["floor_z"] = np.array([float(scene.get("azimuth_floor_z_m", 0.0))])
    np.savez_compressed(output / "readback_geometry.npz", **arrays)
    stats["furniture_bounds_min"] = furniture_points.min(0).tolist()
    stats["furniture_bounds_max"] = furniture_points.max(0).tolist()
    stats["initial_collection_hidden"] = bool(stored_hide_render)
    stats["initial_viewport_hidden"] = bool(stored_hide_viewport)
    stats["refined_collection_visible"] = not bool(bpy.data.collections["Human_Refined"].hide_render)
    initial_collection.hide_render = stored_hide_render
    initial_collection.hide_viewport = stored_hide_viewport
    write_json(output / "blender_readback.json", stats)


def edit_scene(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=config["blend"], load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    initial_collection = bpy.data.collections.get("Human_Initial")
    if initial_collection is not None:
        initial_collection.hide_viewport = False
        initial_collection.hide_render = False
    refined_collection = bpy.data.collections.get("Human_Refined")
    if refined_collection is not None:
        refined_collection.hide_viewport = False
        refined_collection.hide_render = False
    bpy.context.view_layer.update()
    initial_rig, initial_skin = get_human_objects(scene, "initial")
    refined_rig, refined_skin = get_human_objects(scene, "refined")
    furniture = scene.objects.get("Armchair_High")
    furniture_before = np.array([list(furniture.matrix_world @ v.co) for v in furniture.data.vertices])
    initial_quats = {
        "initial": {name: initial_rig.pose.bones[name].rotation_quaternion.copy() for name in JOINT_NAMES},
        "refined": {name: refined_rig.pose.bones[name].rotation_quaternion.copy() for name in JOINT_NAMES},
    }
    arrays = {}
    reports = {}
    for item in config["edits"]:
        target = item["human"]
        target_rig, target_skin = (initial_rig, initial_skin) if target == "initial" else (refined_rig, refined_skin)
        other_rig, other_skin = (refined_rig, refined_skin) if target == "initial" else (initial_rig, initial_skin)
        for name, quat in initial_quats[target].items():
            target_rig.pose.bones[name].rotation_quaternion = quat
        before = measure_human(target_rig, target_skin)
        other_before = measure_human(other_rig, other_skin)
        furniture_before_edit = np.array([list(furniture.matrix_world @ v.co) for v in furniture.data.vertices])
        bone = target_rig.pose.bones[item["bone"]]
        edited_quat = initial_quats[target][item["bone"]] @ Quaternion(
            Vector(item["axis"]), np.deg2rad(float(item["angle_deg"])))
        bone.rotation_quaternion = edited_quat
        bpy.context.view_layer.update()
        edited = measure_human(target_rig, target_skin)
        other_after = measure_human(other_rig, other_skin)
        prefix = f"COURSE {item['bone']} "
        driven_values = {key.name: float(key.value) for key in target_skin.data.shape_keys.key_blocks
                         if key.name.startswith(prefix)}
        furniture_after = np.array([list(furniture.matrix_world @ v.co) for v in furniture.data.vertices])
        bone.rotation_quaternion = initial_quats[target][item["bone"]]
        bpy.context.view_layer.update()
        restored = measure_human(target_rig, target_skin)
        name = item["name"]
        for phase, snapshot in (("before", before), ("edited", edited), ("restored", restored)):
            for key in ("vertices", "joints", "root"):
                arrays[f"{name}_{phase}_{key}"] = snapshot[key]
        arrays[f"{name}_other_before_vertices"] = other_before["vertices"]
        arrays[f"{name}_other_after_vertices"] = other_after["vertices"]
        arrays[f"{name}_furniture_before"] = furniture_before_edit
        arrays[f"{name}_furniture_after"] = furniture_after
        reports[name] = {
            "bone": item["bone"], "joint_index": item["joint_index"], "human": target,
            "axis": item["axis"], "angle_deg": item["angle_deg"],
            "corrective_values": driven_values,
            "restored_max_vertex_difference_mm": float(
                np.max(np.linalg.norm(restored["vertices"] - before["vertices"], axis=1)) * 1000.0),
            "other_human_max_change_mm": float(
                np.max(np.linalg.norm(other_after["vertices"] - other_before["vertices"], axis=1)) * 1000.0),
            "furniture_max_change_mm": float(
                np.max(np.linalg.norm(furniture_after - furniture_before_edit, axis=1)) * 1000.0),
        }
    # Render edited left elbow preview for visual evidence (in memory; blend unchanged).
    if config.get("render_edit_preview"):
        first = next((item for item in config["edits"] if item["name"] == "left_elbow"),
                     config["edits"][0])
        target_rig, target_skin = (initial_rig, initial_skin) if first["human"] == "initial" else (refined_rig, refined_skin)
        bone = target_rig.pose.bones[first["bone"]]
        bone.rotation_quaternion = initial_quats[first["human"]][first["bone"]] @ Quaternion(
            Vector(first["axis"]), np.deg2rad(float(first["angle_deg"])))
        bpy.context.view_layer.update()
        diagnostics = bpy.data.collections.get("Diagnostics")
        createdAt = None
        try:
            diagnostics_collection = diagnostics or new_collection("Diagnostics")
            overlay = add_skeleton_overlay(target_rig, diagnostics_collection, (1.0, 0.20, 0.10))
            diagnostics_collection.hide_render = False
            diagnostics_collection.hide_viewport = False
            overlay.hide_render = False
            set_skin_transparency(target_skin, 0.24)
            camera = scene.objects.get("Presentation_Camera")
            if camera is not None:
                render_view(scene, camera, first["human"], output / "preview_edit_left_elbow.png",
                            bpy.data.collections["Human_Initial"], bpy.data.collections["Human_Refined"])
            set_skin_transparency(target_skin, 1.0)
        except Exception as exc:
            reports["_edit_preview_warning"] = str(exc)
        finally:
            bone.rotation_quaternion = initial_quats[first["human"]][first["bone"]]
            if diagnostics is not None:
                diagnostics.hide_render = True
                diagnostics.hide_viewport = True
    np.savez_compressed(output / "edit_geometry.npz", **arrays)
    write_json(output / "bone_edit_validation.json", {
        "blender_version": bpy.app.version_string, "edits": reports,
        "blend_unchanged_sha256": file_sha(config["blend"]),
    })


if __name__ == "__main__":
    action, config_path, output_path = sys.argv[sys.argv.index("--") + 1:]
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    {"export_scene": export_scene, "verify_scene": verify_scene, "edit_scene": edit_scene}[action](
        config, Path(output_path))
