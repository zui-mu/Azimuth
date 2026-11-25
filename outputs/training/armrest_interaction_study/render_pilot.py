"""Render the six calibrated armchair views in the same Blender scene as the original C study."""
from hashlib import sha256
from pathlib import Path
import shutil
import sys

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
import render_cases as scene_tools
from furniture import geometry, read, write

CAPTURES = HERE / "captures"
rv = scene_tools.render_views


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_mesh(row):
    path = HERE / "references" / "cases" / row["id"] / "reference" / "mesh.npz"
    vertices, faces = scene_tools.base.load_mesh(path)
    with np.load(path, allow_pickle=False) as archive:
        joints = archive["joints_m" if "joints_m" in archive else "joints"]
    if joints.shape != (55, 3):
        raise ValueError(f"Unexpected joints in {path}")
    return vertices, faces, joints


def update_actor(actor, vertices):
    actor.data.vertices.foreach_set("co", np.ascontiguousarray(vertices, dtype=np.float32).ravel())
    actor.data.update()
    bpy.context.view_layer.update()


def save_png(scene, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending.png")
    scene.render.filepath = str(temp)
    if "FINISHED" not in bpy.ops.render.render(write_still=True) or not rv.complete_png(temp):
        raise RuntimeError(f"Blender did not produce a complete PNG at {temp}")
    temp.replace(path)
    return digest(path)


def capture_empty(scene, asset, specs, cameras):
    folder = CAPTURES / "empty" / asset["id"] / "views"
    inputs = {"asset": digest(HERE / "furniture" / asset["id"] / "furniture.json"),
              "scene": digest(scene_tools.PROJECT / "model" / "chair.blend"),
              "script": digest(Path(__file__)), "cameras": cameras}
    receipt = read(folder / "capture.json") if (folder / "capture.json").is_file() else {}
    hashes = {}
    for spec, record in zip(specs, cameras, strict=True):
        rv.apply_camera(scene.camera, spec)
        path = folder / record["image"]
        if (receipt.get("source") == inputs and rv.complete_png(path)
                and digest(path) == receipt["images"].get(record["image"])):
            hashes[record["image"]] = receipt["images"][record["image"]]
        else:
            hashes[record["image"]] = save_png(scene, path)
    write(folder / "cameras.json", cameras)
    write(folder / "registration.json", {"furniture": asset["id"], "world_from_furniture": np.eye(4).tolist()})
    write(folder / "capture.json", {"source": inputs, "images": hashes})


def capture_case(scene, actor, faces, asset, row, specs, cameras, receipt):
    folder = CAPTURES / "cases" / row["id"] / "views"
    source = HERE / "references" / "cases" / row["id"] / "reference" / "mesh.npz"
    signature = {
        "mesh": digest(source),
        "asset": digest(HERE / "furniture" / asset["id"] / "furniture.json"),
        "script": digest(Path(__file__)),
        "chair_scene": digest(scene_tools.PROJECT / "model" / "chair.blend"),
        "cameras": cameras,
    }
    previous = read(folder / "capture.json") if (folder / "capture.json").is_file() else {}
    vertices, current_faces, joints = load_mesh(row)
    np.testing.assert_array_equal(current_faces, faces)
    update_actor(actor, vertices)
    write(folder / "cameras.json", cameras)
    write(folder / "registration.json", {"furniture": asset["id"], "world_from_furniture": np.eye(4).tolist()})
    hashes = {}
    maximum = 0.0
    for spec, record in zip(specs, cameras, strict=True):
        if rv.apply_camera(scene.camera, spec) != record:
            raise ValueError("Camera changed between captures")
        check = rv.check_projection(scene, scene.camera, record, np.vstack((joints, vertices[::50])))
        if check["joint_in_frame_count"] != len(joints):
            raise ValueError(f"Body cropped in {row['id']}, {record['id']}")
        maximum = max(maximum, check["projection_max_px"])
        name = record["image"]
        path = folder / name
        if (previous.get("source") == signature and rv.complete_png(path)
                and digest(path) == previous.get("images", {}).get(name)):
            hashes[name] = previous["images"][name]
        else:
            hashes[name] = save_png(scene, path)
    write(folder / "capture.json", {"source": signature, "images": hashes, "projection_max_px": maximum})
    receipt[row["id"]] = {"views": len(hashes), "projection_max_px": maximum}
    print("Photographed", row["id"], flush=True)


def capture_conflict(scene, actor, rows, high_asset, specs, cameras):
    # Only the hidden pose used by the final auxiliary render changes. All three
    # photographs still show the high furniture, from their original cameras.
    target = next(row for row in rows if row["furniture"] == high_asset and row["action"] == "right_rest")
    source = next(row for row in rows if row["family"] == target["family"]
                  and row["action"] == target["action"] and row["furniture"] != high_asset)
    clean = CAPTURES / "cases" / target["id"] / "views"
    probe = CAPTURES / "probes" / "wrong_auxiliary" / "views"
    subset = [cameras[i] for i in (1, 3, 5)]
    for record in subset[:2]:
        destination = probe / record["image"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clean / record["image"], destination)
    vertices, _, _ = load_mesh(source)
    update_actor(actor, vertices)
    rv.apply_camera(scene.camera, specs[5])
    save_png(scene, probe / subset[-1]["image"])
    write(probe / "cameras.json", subset)
    shutil.copyfile(clean / "registration.json", probe / "registration.json")
    write(probe.parent / "reference.json", {
        "target": target["id"], "auxiliary_pose": source["id"], "replaced_camera": subset[-1]["id"],
        "images": {record["image"]: digest(probe / record["image"]) for record in subset},
    })


def main():
    empty_only = "--empty-only" in sys.argv
    rows = [] if empty_only else read(HERE / "references" / "pilot.json")["examples"]
    names = ({path.parent.name for path in (HERE / "furniture").glob("*/furniture.json")}
             if empty_only else {row["furniture"] for row in rows})
    assets = [geometry(HERE / "furniture" / name) for name in sorted(names)]
    def top(asset):
        return max(box["max"][2] for box in asset["collision_boxes"] if "armrest" in box["name"].lower())
    high = max(assets, key=top)["id"]
    specs = list(scene_tools.specs("train"))
    receipt = {}
    for asset in assets:
        cases = [row for row in rows if row["furniture"] == asset["id"]]
        scene, _ = scene_tools.new_scene(asset)
        rv.WIDTH, rv.HEIGHT = 512, 384
        rv.configure(scene, "BLENDER_EEVEE", 8)
        camera = scene.camera
        camera.data.type, camera.data.sensor_fit = "PERSP", "HORIZONTAL"
        camera.data.sensor_width, camera.data.clip_start = 36.0, 0.03
        cameras = [rv.apply_camera(camera, spec) for spec in specs]
        capture_empty(scene, asset, specs, cameras)
        if empty_only:
            continue
        vertices, faces, _ = load_mesh(cases[0])
        actor = scene_tools.base.add_human(scene, vertices, faces)
        for row in cases:
            capture_case(scene, actor, faces, asset, row, specs, cameras, receipt)
        if asset["id"] == high:
            capture_conflict(scene, actor, rows, high, specs, cameras)
    if empty_only:
        print("Rendered the six empty views for", len(assets), "furniture layouts.")
        return
    write(CAPTURES / "pilot.json", {"cases": receipt, "train_indices": [0, 2, 4], "replay_indices": [1, 3, 5]})
    print("Rendered", sum(row["views"] for row in receipt.values()), "clean RGB views and one conflicting triplet.")


if __name__ == "__main__":
    main()
