"""Headless Blender worker for R4-B.1 human pose write and independent readback."""

import hashlib
import json
import os
from pathlib import Path
import re
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

ARMATURE = "SMPL-X skeleton"
SKIN = "SMPL-X neutral | seated"
ELBOW = "elbow.L"
CORRECTIVE = "SMPL-X corrective offsets | seated reference"
DRIVEN_PREFIX = "E1 Left elbow "
GENERIC_PREFIX = "R4B1 "
ROTATION_ENTRIES = (
    "1-2*(y*y+z*z)/n", "2*(x*y-w*z)/n", "2*(x*z+w*y)/n",
    "2*(x*y+w*z)/n", "1-2*(x*x+z*z)/n", "2*(y*z-w*x)/n",
    "2*(x*z-w*y)/n", "2*(y*z+w*x)/n", "1-2*(x*x+y*y)/n",
)
QUATERNION_NORM = "max(w*w+x*x+y*y+z*z,1e-12)"
_SHA_RE = re.compile(r"[0-9a-f]{64}\Z")
_ALLOWED_FAULTS = {None, "double-root", "swap-axes", "unit-multiplier", "missing-armature", "stale-corrective"}
_EDIT_NAME_RE = re.compile(r"[A-Za-z0-9_]+")


def write_json(path, doc):
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _is_link_like(path):
    path = Path(path)
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def _check_no_link_path(path, *, ancestors=False):
    current = Path(os.path.abspath(path))
    if ancestors:
        while True:
            if (current.exists() or current.is_symlink()) and _is_link_like(current):
                raise ValueError(f"Link/junction path is forbidden: {current}")
            if current.parent == current:
                return
            current = current.parent
    elif (current.exists() or current.is_symlink()) and _is_link_like(current):
        raise ValueError(f"Link/junction path is forbidden: {current}")


def _require_file(path, label):
    path = Path(path)
    _check_no_link_path(path)
    if not path.is_file():
        raise ValueError(f"Missing {label}: {path}")
    return path


def _file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_valid(value):
    return isinstance(value, str) and bool(_SHA_RE.fullmatch(value))


def _valid_binding(binding, names=None):
    if not isinstance(binding, dict):
        return False
    if not _sha_valid(binding.get("sha256")):
        return False
    parents = binding.get("parents")
    if not isinstance(parents, list) or not parents or parents[0] is not None:
        return False
    if names is not None and len(parents) != len(names):
        return False
    position = {name: i for i, name in enumerate(names)} if names is not None else None
    for i, parent in enumerate(parents[1:], 1):
        if not isinstance(parent, str) or (names is not None and parent not in position):
            return False
        if position is not None and position[parent] >= i:
            return False
    if binding.get("vertices") != 10475 or isinstance(binding.get("vertices"), bool):
        return False
    if binding.get("triangles") != 20908 or isinstance(binding.get("triangles"), bool):
        return False
    return True


def binding_matches(actual, expected, names=None):
    if not _valid_binding(actual, names) or not _valid_binding(expected, names):
        return False
    return all(actual.get(key) == expected.get(key) for key in ("sha256", "parents", "vertices", "triangles"))


def _validate_joint_order(names):
    if not isinstance(names, list) or len(names) != 55 or len(set(names)) != 55 or not all(isinstance(n, str) for n in names):
        raise ValueError("Expected a unique 55-joint name order")
    return names


def _parse_editable_bones(editable_bones, names):
    if not isinstance(editable_bones, list) or not editable_bones or len(set(editable_bones)) != len(editable_bones):
        raise ValueError("editable_bones must be a non-empty unique list")
    for bone in editable_bones:
        if not isinstance(bone, str) or bone not in names or names.index(bone) == 0:
            raise ValueError(f"Invalid editable bone: {bone!r}")
    return editable_bones


def _parse_edits(edits, names, editable_bones):
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits must be a non-empty list")
    parsed, seen = [], set()
    for item in edits:
        if not isinstance(item, dict):
            raise ValueError("Edit must be an object")
        name = item.get("name")
        if not isinstance(name, str) or not _EDIT_NAME_RE.fullmatch(name) or name in seen:
            raise ValueError("Edit name must be a unique simple identifier")
        seen.add(name)
        bone = item.get("bone")
        if not isinstance(bone, str) or bone not in names or bone not in editable_bones:
            raise ValueError(f"Edit bone is not registered as editable: {bone!r}")
        index = item.get("joint_index")
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or int(index) != names.index(bone):
            raise ValueError("Edit joint_index must match the registered joint")
        axis = np.asarray(item.get("axis", (1, 0, 0)), dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.linalg.norm(axis) > 0:
            raise ValueError("Edit axis must be a finite non-zero 3-vector")
        angle = item.get("angle_deg")
        if angle is None or isinstance(angle, bool) or not np.isfinite(float(angle)):
            raise ValueError("Edit angle_deg must be finite")
        parsed.append({"name": name, "bone": bone, "joint_index": int(index),
                       "axis": axis.tolist(), "angle_deg": float(angle)})
    return parsed


def _prefix(bone):
    return DRIVEN_PREFIX if bone == ELBOW else f"{GENERIC_PREFIX}{bone} "


def _key_name(bone, index):
    return f"{_prefix(bone)}{index}"


def _planned_target_checks(output, body_path, planned_names):
    output = Path(output)
    _check_no_link_path(output, ancestors=True)
    body_path = Path(body_path)
    for name in planned_names:
        target = output / name
        if _same_path(target, body_path):
            raise ValueError("Refusing to overwrite source bound human")
        if target.exists() or target.is_symlink():
            raise ValueError(f"Refusing to overwrite existing target: {target}")


def _same_path(left, right):
    def norm(path):
        raw = Path(os.path.abspath(path))
        return os.path.normcase(str(raw)), os.path.normcase(str(raw.resolve(strict=False)))
    return norm(left) == norm(right)


def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)


def require_body(names):
    scene = bpy.context.scene
    if scene.unit_settings.system != "METRIC" or scene.unit_settings.scale_length != 1.0:
        raise ValueError("Expected one Blender unit per metre")
    rig, skin = (scene.objects.get(name) for name in (ARMATURE, SKIN))
    if rig is None or skin is None or rig.type != "ARMATURE" or skin.type != "MESH":
        raise ValueError("Missing specified SMPL-X armature or skin object")
    if (rig.parent is not None or skin.parent != rig or rig.data.pose_position != "POSE"
            or set(rig.pose.bones.keys()) != set(names)
            or rig.pose.bones[ELBOW].rotation_mode != "QUATERNION"):
        raise ValueError("Unexpected SMPL-X hierarchy, root or pose convention")
    if (len(skin.modifiers) != 1 or skin.modifiers[0].type != "ARMATURE"
            or skin.modifiers[0].object != rig or not skin.modifiers[0].use_vertex_groups
            or skin.modifiers[0].use_deform_preserve_volume
            or set(skin.vertex_groups.keys()) != set(names)):
        raise ValueError("Expected the original linear Armature binding")
    if len(skin.data.vertices) != 10475 or len(skin.data.polygons) != 20908:
        raise ValueError("Unexpected skin vertex/triangle counts")
    return rig, skin


def signature(rig, skin, names):
    bones = [rig.data.bones[name] for name in names]
    parents = [bone.parent.name if bone.parent else None for bone in bones]
    signature_hash = hashlib.sha256()
    signature_hash.update(json.dumps({"bones": names, "parents": parents,
                                      "materials": [mat.name if mat else None for mat in skin.data.materials]},
                                     sort_keys=True).encode("utf-8"))
    for value in (np.array([tuple(p.vertices) for p in skin.data.polygons], dtype="<i4"),
                  np.array([list(map(list, b.matrix_local)) for b in bones], dtype="<f4"),
                  np.array([list(v.co) for v in skin.data.vertices], dtype="<f4")):
        signature_hash.update(value.tobytes())
    weights = np.zeros((len(skin.data.vertices), len(bones)), dtype="<f4")
    index = {g.index: names.index(g.name) for g in skin.vertex_groups}
    for vertex in skin.data.vertices:
        for group in vertex.groups:
            weights[vertex.index, index[group.group]] = group.weight
    signature_hash.update(weights.tobytes())
    return {"sha256": signature_hash.hexdigest(), "parents": parents,
            "vertices": len(skin.data.vertices), "triangles": len(skin.data.polygons),
            "bones": len(bones), "vertex_groups": len(skin.vertex_groups)}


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


def add_correctives(rig, skin, template, axis_map, names, editable_bones):
    if tuple(skin.data.shape_keys.key_blocks.keys()) != ("Basis", CORRECTIVE):
        raise ValueError("Expected reference corrective shape keys")
    count = len(skin.data.vertices)
    basis_coords = np.empty(3 * count, dtype=np.float32)
    skin.data.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis_coords)
    with np.load(template, allow_pickle=False) as source:
        posedirs = source["posedirs"].reshape(count, 3, -1)
        for bone in editable_bones:
            joint_index = names.index(bone)
            if joint_index < 1:
                raise ValueError("Root joint has no SMPL-X pose corrective basis")
            pose_bone = rig.pose.bones[bone]
            if pose_bone.rotation_mode != "QUATERNION":
                raise ValueError(f"Editable bone must use quaternion rotation: {bone}")
            ref = np.array(pose_bone.rotation_quaternion.to_matrix())
            to_rig = np.array(pose_bone.bone.matrix_local.to_3x3())
            from_native = to_rig.T @ axis_map
            native_basis = posedirs[:, :, 9 * (joint_index - 1):9 * joint_index]
            for index, term in enumerate(ROTATION_ENTRIES):
                axis = np.zeros((3, 3))
                axis.flat[index] = 1.0
                native = from_native.T @ axis @ from_native
                delta = (native_basis @ native.ravel()) @ axis_map.T
                key = skin.shape_key_add(name=_key_name(bone, index), from_mix=False)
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
                    raise ValueError(f"Corrective {bone} {index} requires unsafe Python driver evaluation")


def add_table(path):
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as cad:
        vertices, faces = cad["vertices"], cad["faces"]
    if not isinstance(vertices, np.ndarray) or not isinstance(faces, np.ndarray):
        raise ValueError("Invalid CAD arrays")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Invalid CAD shape")
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Invalid CAD mesh")
    if faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid CAD faces")
    mesh = bpy.data.meshes.new("R4B check table")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    if mesh.validate():
        raise ValueError("Blender changed original CAD")
    obj = bpy.data.objects.new("R4B check table", mesh)
    bpy.context.scene.collection.objects.link(obj)
    actual = np.array([list(obj.matrix_world @ v.co) for v in mesh.vertices])
    return float(np.linalg.norm(actual - vertices, axis=1).max() * 1000.0)


def build_pose(config, output):
    required = ("body", "template", "parameters", "joint_order", "model_to_furniture",
                "expected_binding", "template_sha256", "source_body_sha256")
    if not isinstance(config, dict) or any(key not in config for key in required):
        raise ValueError("build_pose config is missing required fields")
    names = _validate_joint_order(config["joint_order"])
    expected_binding = config["expected_binding"]
    if not _valid_binding(expected_binding, names):
        raise ValueError("Invalid or incomplete expected binding")
    editable_bones = _parse_editable_bones(config.get("editable_bones", [ELBOW]), names)
    body_path = _require_file(config["body"], "source bound human")
    template_path = _require_file(config["template"], "template")
    parameters_path = _require_file(config["parameters"], "native rotations")
    if not _sha_valid(config["template_sha256"]) or _file_sha(template_path) != config["template_sha256"]:
        raise ValueError("Template SHA-256 mismatch before export")
    if not _sha_valid(config["source_body_sha256"]) or _file_sha(body_path) != config["source_body_sha256"]:
        raise ValueError("Source bound body SHA-256 mismatch before export")
    axis = np.asarray(config["model_to_furniture"], dtype=float)
    if axis.shape != (3, 3) or not np.isfinite(axis).all():
        raise ValueError("Invalid model_to_furniture matrix")
    with np.load(parameters_path, allow_pickle=False) as data:
        if "rotations" not in data.files or "translation" not in data.files:
            raise ValueError("Native rotation archive missing fields")
        native = np.asarray(data["rotations"], dtype=float)
        translation = np.asarray(data["translation"], dtype=float)
    if native.shape != (55, 3, 3) or translation.shape != (3,) or not np.isfinite(native).all() or not np.isfinite(translation).all():
        raise ValueError("Expected finite native rotations (55, 3, 3) and translation (3,)")
    gram = native @ np.swapaxes(native, 1, 2)
    if np.abs(gram - np.eye(3)).max() > 1e-4 or np.abs(np.linalg.det(native) - 1.0).max() > 1e-4:
        raise ValueError("Native rotations must be proper orthonormal matrices")
    output = Path(output)
    destination = output / "posed_body.blend"
    _planned_target_checks(output, body_path, ("posed_body.blend", "export_receipt.json"))
    if _same_path(destination, template_path) or _same_path(destination, parameters_path):
        raise ValueError("Output destination aliases an input file")
    open_scene(body_path)
    rig, skin = require_body(names)
    binding = signature(rig, skin, names)
    if not binding_matches(binding, expected_binding, names):
        raise ValueError("Source bound human identity differs from expected binding")
    for name, matrix in zip(names, native, strict=True):
        bone = rig.pose.bones[name]
        rest = np.array(bone.bone.matrix_local.to_3x3())
        blender = rest.T @ axis @ matrix @ axis.T @ rest
        bone.rotation_mode = "QUATERNION"
        bone.matrix_basis = Matrix(blender.tolist()).to_4x4()
    rig.matrix_world = Matrix.Translation((axis @ translation).tolist())
    keys = skin.data.shape_keys
    if keys is None or tuple(keys.key_blocks.keys())[:2] != ("Basis", CORRECTIVE):
        raise ValueError("Missing reference corrective shape keys")
    for block in list(keys.key_blocks):
        if block.name in ("Basis", CORRECTIVE):
            continue
        if block.name.startswith(DRIVEN_PREFIX) or block.name.startswith(GENERIC_PREFIX):
            block.driver_remove("value")
            skin.shape_key_remove(block)
        else:
            raise ValueError(f"Unexpected shape key in source bound human: {block.name}")
    count = len(skin.data.vertices)
    with np.load(template_path, allow_pickle=False) as template:
        basis = template["posedirs"].reshape(count * 3, -1)
        if not np.array_equal(np.array([tuple(p.vertices) for p in skin.data.polygons]), template["f"]):
            raise ValueError("Pose template and bound skin topology disagree")
        identity = np.eye(3)
        offsets = (basis @ (native[1:] - identity).ravel()).reshape(count, 3) @ axis.T
    neutral = np.empty(count * 3, dtype=np.float32)
    keys.key_blocks["Basis"].data.foreach_get("co", neutral)
    key = keys.key_blocks[CORRECTIVE]
    key.data.foreach_set("co", neutral + offsets.astype(np.float32).ravel())
    key.value = 1.0
    bpy.context.view_layer.update()
    add_correctives(rig, skin, template_path, axis, names, editable_bones)
    bpy.context.view_layer.update()
    if signature(rig, skin, names) != binding:
        raise ValueError("Pose export altered bound human identity")
    output.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Refusing to overwrite existing bound human")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(destination))
    rest_bases = {bone: np.array(rig.data.bones[bone].matrix_local.to_3x3()).tolist() for bone in editable_bones}
    write_json(output / "export_receipt.json", {
        "binding": binding, "root": np.array(rig.matrix_world).tolist(),
        "left_elbow_rest_basis": rest_bases.get(ELBOW),
        "editable_rest_bases": rest_bases, "dynamic_corrective_bones": editable_bones,
        "blender_version": bpy.app.version_string, "body_sha256": _file_sha(destination),
        "joint_names": list(names), "bone_count": len(rig.data.bones),
        "armature_scale": list(rig.scale), "skin_vertices": count, "skin_triangles": len(skin.data.polygons),
        "driven_correctives": 9 * len(editable_bones),
    })


def verify_pose(config, output):
    required = ("body", "joint_order", "expected_binding")
    if not isinstance(config, dict) or any(key not in config for key in required):
        raise ValueError("verify_pose config is missing required fields")
    names = _validate_joint_order(config["joint_order"])
    expected_binding = config["expected_binding"]
    if not _valid_binding(expected_binding, names):
        raise ValueError("Invalid or incomplete expected binding")
    editable_bones = _parse_editable_bones(config.get("editable_bones", [ELBOW]), names)
    fault = config.get("fault")
    if fault not in _ALLOWED_FAULTS:
        raise ValueError(f"Unsupported diagnostic fault: {fault!r}")
    edits = config.get("edits")
    if edits is None:
        edits = [{"name": "left_elbow", "bone": ELBOW, "joint_index": names.index(ELBOW),
                  "axis": [1, 0, 0], "angle_deg": config.get("edit_degrees", 20.0)}]
    parsed = _parse_edits(edits, names, editable_bones)
    body_path = _require_file(config["body"], "bound human body")
    cad_mesh = config.get("cad_mesh")
    if cad_mesh is not None:
        cad_mesh = _require_file(cad_mesh, "CAD mesh")
    output = Path(output)
    _planned_target_checks(output, body_path, ("reloaded_geometry.npz", "blender_readback.json"))
    if cad_mesh is not None and any(_same_path(output / n, cad_mesh) for n in ("reloaded_geometry.npz", "blender_readback.json")):
        raise ValueError("Output target aliases CAD input")
    open_scene(body_path)
    rig, skin = require_body(names)
    for bone in editable_bones:
        if rig.pose.bones[bone].rotation_mode != "QUATERNION":
            raise ValueError(f"Editable bone does not use quaternion rotation: {bone}")
    binding = signature(rig, skin, names)
    if not binding_matches(binding, expected_binding, names):
        raise ValueError("Readback bound human identity mismatch and no empty-binding bypass is allowed")
    table_error = add_table(cad_mesh)
    if fault == "double-root":
        rig.matrix_world = Matrix.Translation((0.1, 0.0, 0.0)) @ rig.matrix_world
    elif fault == "swap-axes":
        rig.matrix_world = Matrix.Rotation(np.pi / 2, 4, "X") @ rig.matrix_world
    elif fault == "unit-multiplier":
        rig.matrix_world = Matrix.Scale(1000.0, 4) @ rig.matrix_world
    elif fault == "missing-armature":
        skin.modifiers.remove(skin.modifiers[0])
    animation = skin.data.shape_keys.animation_data
    drivers = list(animation.drivers) if animation is not None else []
    driven = []
    for bone in editable_bones:
        prefix = _prefix(bone)
        bone_drivers = [f for f in drivers if prefix in f.data_path]
        if len(bone_drivers) != 9 or any(not f.driver.is_simple_expression for f in bone_drivers):
            raise ValueError(f"Missing native corrective driver expressions for {bone}")
        driven.extend(bone_drivers)
    if len(driven) != 9 * len(editable_bones):
        raise ValueError("Unexpected driven corrective count")
    if fault == "stale-corrective":
        for curve in driven:
            curve.mute = True
    initial_quats = {name: rig.pose.bones[name].rotation_quaternion.copy() for name in names}
    arrays = {}
    report_edits = {}
    before_all = None
    for item in parsed:
        for name, quat in initial_quats.items():
            rig.pose.bones[name].rotation_quaternion = quat
        before = measure(rig, skin, names)
        if before_all is None:
            before_all = before
        pose_bone = rig.pose.bones[item["bone"]]
        pose_bone.rotation_quaternion = initial_quats[item["bone"]] @ Quaternion(
            Vector(item["axis"]), np.deg2rad(item["angle_deg"]))
        edited = measure(rig, skin, names)
        bone_prefix = _prefix(item["bone"])
        values = [key.value for key in skin.data.shape_keys.key_blocks if key.name.startswith(bone_prefix)]
        pose_bone.rotation_quaternion = initial_quats[item["bone"]]
        restored = measure(rig, skin, names)
        name = item["name"]
        for phase, snapshot in (("before", before), ("edited", edited), ("restored", restored)):
            for field, value in snapshot.items():
                arrays[f"{name}_{phase}_{field}"] = value
        restore_diff = float(np.max(np.abs(restored["vertices"] - before["vertices"])) * 1000.0)
        report_edits[name] = {
            "bone": item["bone"], "joint_index": item["joint_index"], "axis": item["axis"],
            "angle_deg": item["angle_deg"], "corrective_values_after_edit": values,
            "driven_correctives_for_bone": len(values),
            "restored_max_vertex_difference_mm": restore_diff,
        }
    first = parsed[0]
    legacy = {}
    for phase in ("before", "edited", "restored"):
        for field in ("vertices", "joints", "root"):
            legacy[f"{phase}_{field}"] = arrays[f"{first['name']}_{phase}_{field}"]
    arrays.update(legacy)
    np.savez_compressed(output / "reloaded_geometry.npz", **arrays)
    write_json(output / "blender_readback.json", {
        "binding": binding, "cad_max_error_mm": table_error,
        "armature_binding_intact": any(mod.type == "ARMATURE" and mod.object == rig for mod in skin.modifiers),
        "corrective_values_after_edit": report_edits[first["name"]]["corrective_values_after_edit"],
        "blender_version": bpy.app.version_string, "armature_scale": list(rig.scale),
        "bone_count": len(rig.data.bones), "skin_vertices": len(skin.data.vertices),
        "skin_triangles": len(skin.data.polygons), "vertex_groups": len(skin.vertex_groups),
        "driven_correctives": len(driven), "editable_bones": editable_bones,
        "edits": report_edits, "edit_order": [item["name"] for item in parsed],
        "armature_children": [bone.name for bone in rig.data.bones if bone.parent is None],
        "pose_bone_count": len(rig.pose.bones),
    })


if __name__ == "__main__":
    action, config_path, output_path = sys.argv[sys.argv.index("--") + 1:]
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    {"build_pose": build_pose, "verify_pose": verify_pose}[action](config, Path(output_path))
