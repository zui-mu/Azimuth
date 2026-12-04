"""Apply an absolute native SMPL-X pose to the verified E1 binding."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_asset import (  # noqa: E402
    CORRECTIVE, DRIVEN_PREFIX, ELBOW, add_elbow_correctives, open_scene, require_body, signature, write_json,
)


def export(config, output):
    open_scene(config["body"])
    names = config["joint_order"]
    rig, skin = require_body(names)
    binding = signature(rig, skin, names)
    axis = np.asarray(config["model_to_furniture"])
    with np.load(config["parameters"], allow_pickle=False) as data:
        native, translation = data["rotations"], data["translation"]
    for name, matrix in zip(names, native, strict=True):
        bone = rig.pose.bones[name]
        rest = np.array(bone.bone.matrix_local.to_3x3())
        blender = rest.T @ axis @ matrix @ axis.T @ rest
        bone.rotation_mode = "QUATERNION"
        bone.matrix_basis = Matrix(blender.tolist()).to_4x4()
    rig.matrix_world = Matrix.Translation((axis @ translation).tolist())

    keys = skin.data.shape_keys
    for block in list(keys.key_blocks):
        if block.name.startswith(DRIVEN_PREFIX):
            block.driver_remove("value")
            skin.shape_key_remove(block)
    count = len(skin.data.vertices)
    with np.load(config["template"], allow_pickle=False) as template:
        basis = template["posedirs"].reshape(count*3, -1)
        if not np.array_equal(np.array([tuple(p.vertices) for p in skin.data.polygons]), template["f"]):
            raise ValueError("G1 pose template and E1 skin topology disagree")
        offsets = (basis @ (native[1:]-np.eye(3)).ravel()).reshape(count, 3) @ axis.T
    neutral = np.empty(count*3, dtype=np.float32)
    keys.key_blocks["Basis"].data.foreach_get("co", neutral)
    key = keys.key_blocks[CORRECTIVE]
    key.data.foreach_set("co", neutral + offsets.astype(np.float32).ravel())
    key.value = 1.
    add_elbow_correctives(rig, skin, config["template"], axis)
    bpy.context.view_layer.update()
    if signature(rig, skin, names) != binding:
        raise ValueError("G1 export altered the E1 binding")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "posed_body.blend"))
    write_json(output / "g1_binding.json", {"binding": binding, "root": np.array(rig.matrix_world).tolist(),
               "left_elbow_rest_basis": np.array(rig.data.bones[ELBOW].matrix_local.to_3x3()).tolist()})


if __name__ == "__main__":
    request, destination = sys.argv[sys.argv.index("--")+1:]
    export(json.loads(Path(request).read_text(encoding="utf-8")), Path(destination))
