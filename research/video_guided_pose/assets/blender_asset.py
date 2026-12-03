"""Headless Blender worker for the fixed native .blend asset contract."""

import hashlib
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np


ARMATURE = "SMPL-X skeleton"
SKIN = "SMPL-X neutral | seated"
ELBOW = "elbow.L"
CORRECTIVE = "SMPL-X corrective offsets | seated reference"
DRIVEN_PREFIX = "E1 Left elbow "
# Quaternion rotation matrix entries, before subtracting the reference value.
ROTATION_ENTRIES = (
    "1-2*(y*y+z*z)/n", "2*(x*y-w*z)/n", "2*(x*z+w*y)/n",
    "2*(x*y+w*z)/n", "1-2*(x*x+z*z)/n", "2*(y*z-w*x)/n",
    "2*(x*z-w*y)/n", "2*(y*z+w*x)/n", "1-2*(x*x+y*y)/n",
)
QUATERNION_NORM = "max(w*w+x*x+y*y+z*z,1e-12)"


def write_json(path, doc):
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require_body(names):
    scene = bpy.context.scene
    if scene.unit_settings.system != "METRIC" or scene.unit_settings.scale_length != 1.:
        raise ValueError("Expected one Blender unit per metre")
    rig, skin = (scene.objects.get(name) for name in (ARMATURE, SKIN))
    if rig is None or skin is None or rig.type != "ARMATURE" or skin.type != "MESH":
        raise ValueError("Missing specified SMPL-X armature or skin object")
    if (rig.parent is not None or skin.parent != rig or rig.data.pose_position != "POSE"
            or set(rig.pose.bones.keys()) != set(names)
            or rig.pose.bones[ELBOW].rotation_mode != "QUATERNION"):
        raise ValueError("Unexpected SMPL-X hierarchy, root or pose convention")
    local_data = [rig, skin, rig.data, skin.data, skin.data.shape_keys,
                  *(material for material in skin.data.materials if material)]
    if any(data is not None and data.library for data in local_data) or any(b.constraints for b in rig.pose.bones):
        raise ValueError("Unexpected external library or pose constraint")
    if (len(skin.modifiers) != 1 or skin.modifiers[0].type != "ARMATURE"
            or skin.modifiers[0].object != rig or not skin.modifiers[0].use_vertex_groups
            or skin.modifiers[0].use_deform_preserve_volume
            or set(skin.vertex_groups.keys()) != set(names)):
        raise ValueError("Expected the original linear Armature binding")
    return rig, skin


def signature(rig, skin, names):
    bones = [rig.data.bones[name] for name in names]
    parents = [bone.parent.name if bone.parent else None for bone in bones]
    signature = hashlib.sha256()
    signature.update(json.dumps({"bones": names, "parents": parents,
                                 "materials": [mat.name if mat else None for mat in skin.data.materials]},
                                sort_keys=True).encode("utf-8"))
    for value in (np.array([tuple(p.vertices) for p in skin.data.polygons], dtype="<i4"),
                  np.array([list(map(list, b.matrix_local)) for b in bones], dtype="<f4"),
                  np.array([list(v.co) for v in skin.data.vertices], dtype="<f4")):
        signature.update(value.tobytes())
    weights = np.zeros((len(skin.data.vertices), len(bones)), dtype="<f4")
    index = {g.index: names.index(g.name) for g in skin.vertex_groups}
    for vertex in skin.data.vertices:
        for group in vertex.groups:
            weights[vertex.index, index[group.group]] = group.weight
    signature.update(weights.tobytes())
    return {"sha256": signature.hexdigest(), "parents": parents,
            "vertices": len(skin.data.vertices), "triangles": len(skin.data.polygons)}


def measure(rig, skin, names):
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
    return {"vertices": points,
            "joints": np.array([list(skeleton.matrix_world @ skeleton.pose.bones[name].head) for name in names]),
            "root": np.array(skeleton.matrix_world)}


def add_elbow_correctives(rig, skin, template, axis_map):
    elbow = rig.pose.bones[ELBOW]
    if tuple(skin.data.shape_keys.key_blocks.keys()) != ("Basis", CORRECTIVE):
        raise ValueError("Unexpected reference corrective shape keys")
    ref = np.array(elbow.rotation_quaternion.to_matrix())
    to_rig = np.array(elbow.bone.matrix_local.to_3x3())
    from_native = to_rig.T @ axis_map
    count = len(skin.data.vertices)
    with np.load(template, allow_pickle=False) as source:
        left_elbow = 18
        native_basis = source["posedirs"].reshape(count, 3, -1)[:, :, 9*(left_elbow-1):9*left_elbow]
    basis_coords = np.empty(3*count, dtype=np.float32)
    skin.data.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis_coords)
    for index, term in enumerate(ROTATION_ENTRIES):
        axis = np.zeros((3, 3))
        axis.flat[index] = 1.
        native = from_native.T @ axis @ from_native
        delta = (native_basis @ native.ravel()) @ axis_map.T
        key = skin.shape_key_add(name=f"{DRIVEN_PREFIX}{index}", from_mix=False)
        key.slider_min, key.slider_max = -2., 2.
        key.data.foreach_set("co", (basis_coords + delta.astype(np.float32).ravel()))
        driver = key.driver_add("value").driver
        driver.type = "SCRIPTED"
        for channel, name in enumerate("wxyz"):
            variable = driver.variables.new()
            variable.name = name
            variable.type = "SINGLE_PROP"
            target = variable.targets[0]
            target.id = rig
            target.data_path = f'{elbow.path_from_id()}.rotation_quaternion[{channel}]'
        driver.expression = f"({term.replace('/n', f'/({QUATERNION_NORM})')})-({ref.flat[index]:.16g})"
        if not driver.is_simple_expression:
            raise ValueError(f"Corrective {index} requires unsafe Python driver evaluation")


def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)


def build(config, output):
    names = config["joint_order"]
    body = Path(config["body"])
    open_scene(body)
    rig, skin = require_body(names)
    binding = signature(rig, skin, names)
    source = measure(rig, skin, names)
    rest = np.array(rig.data.bones[ELBOW].matrix_local.to_3x3())
    with np.load(config["template"], allow_pickle=False) as template:
        if not np.array_equal(np.array([tuple(p.vertices) for p in skin.data.polygons]), template["f"]):
            raise ValueError("Skin triangle order differs from the template")
    np.savez_compressed(output / "source_geometry.npz", **source, elbow_rest=rest)

    # Begin the delivered file from an empty scene and append only the original rig and skin.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.
    with bpy.data.libraries.load(str(body), link=False) as (_, target):
        target.objects = [ARMATURE, SKIN]
    for obj in target.objects:
        scene.collection.objects.link(obj)
    rig, skin = require_body(names)
    add_elbow_correctives(rig, skin, config["template"], np.array(config["model_to_furniture"]))
    rig.matrix_world = Matrix(config["placement"]) @ Matrix(source["root"].tolist())
    bpy.context.view_layer.update()
    if signature(rig, skin, names) != binding:
        raise ValueError("Attachment changed original binding identity")
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "posed_body.blend"))
    write_json(output / "source_binding.json", {"binding": binding, "blender_version": bpy.app.version_string})


def add_table(path):
    with np.load(path, allow_pickle=False) as cad:
        vertices, faces = cad["vertices"], cad["faces"]
    mesh = bpy.data.meshes.new("Source table")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    if mesh.validate():
        raise ValueError("Blender changed original CAD")
    obj = bpy.data.objects.new("Source table", mesh)
    bpy.context.scene.collection.objects.link(obj)
    actual = np.array([list(obj.matrix_world @ v.co) for v in mesh.vertices])
    return float(np.linalg.norm(actual - vertices, axis=1).max() * 1000.)


def setup_preview():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.render.resolution_x = 720
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.world = bpy.data.worlds.new("E1 neutral studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (.32, .36, .42, 1)
    background.inputs["Strength"].default_value = .55
    table = scene.objects["Source table"]
    material = bpy.data.materials.new("Review table")
    material.diffuse_color = (.21, .37, .50, 1)
    material.use_nodes = True
    material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.21, .37, .50, 1)
    table.data.materials.append(material)
    camera = bpy.data.objects.new("E1 fixed view", bpy.data.cameras.new("E1 fixed view"))
    scene.collection.objects.link(camera)
    camera.location = (-2.5, -3.0, 2.05)
    camera.rotation_euler = (Vector((.05, .02, .53)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 3.15
    scene.camera = camera
    area = bpy.data.lights.new("E1 soft light", "AREA")
    area.energy, area.size = 230., 4.
    light = bpy.data.objects.new("E1 soft light", area)
    scene.collection.objects.link(light)
    light.location = (-1.1, -.8, 3.5)


def render(path):
    bpy.context.scene.render.filepath = str(path)
    if "FINISHED" not in bpy.ops.render.render(write_still=True) or not path.is_file():
        raise RuntimeError("Missing fixed-view check render")


def verify(config, output):
    open_scene(config["body"])
    names = config["joint_order"]
    rig, skin = require_body(names)
    binding = signature(rig, skin, names)
    table_error = add_table(config["cad_mesh"])
    fault = config.get("fault")
    if fault == "double-root":
        rig.matrix_world = Matrix(config["placement"]) @ rig.matrix_world
    elif fault == "swap-axes":
        rotation = Matrix.Rotation(np.pi / 2, 4, "X")
        rig.matrix_world = rotation @ rig.matrix_world
    elif fault == "unit-multiplier":
        rig.matrix_world = Matrix.Scale(1000., 4) @ rig.matrix_world
    elif fault == "missing-armature":
        skin.modifiers.remove(skin.modifiers[0])
    drivers = skin.data.shape_keys.animation_data.drivers
    driven = [f for f in drivers if DRIVEN_PREFIX in f.data_path]
    if len(driven) != 9 or any(not f.driver.is_simple_expression for f in driven):
        raise ValueError("Missing native corrective driver expressions")
    if fault == "stale-corrective":
        for curve in driven:
            curve.mute = True
    elbow = rig.pose.bones[ELBOW]
    initial = elbow.rotation_quaternion.copy()
    before = measure(rig, skin, names)
    if config["preview"]:
        setup_preview()
        render(output / "reloaded.png")
    elbow.rotation_quaternion = initial @ Quaternion((1, 0, 0), np.deg2rad(config["edit_degrees"]))
    after = measure(rig, skin, names)
    values = [key.value for key in skin.data.shape_keys.key_blocks if key.name.startswith(DRIVEN_PREFIX)]
    if config["preview"]:
        render(output / "left_elbow_edited.png")
    elbow.rotation_quaternion = initial
    restored = measure(rig, skin, names)
    np.savez_compressed(output / "reloaded_geometry.npz",
                        **{f"{phase}_{field}": value for phase, snapshot in
                           (("before", before), ("edited", after), ("restored", restored))
                           for field, value in snapshot.items()})
    write_json(output / "blender_readback.json", dict(binding=binding, cad_max_error_mm=table_error,
               armature_binding_intact=any(mod.type == "ARMATURE" and mod.object == rig for mod in skin.modifiers),
               corrective_values_after_edit=values, blender_version=bpy.app.version_string))


if __name__ == "__main__":
    action, config_path, output_path = sys.argv[sys.argv.index("--") + 1:]
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    {"build": build, "verify": verify}[action](config, Path(output_path))
