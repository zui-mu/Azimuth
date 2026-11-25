"""Replay the public three-image entry point on clean and conflicting views."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

import train_pilot as pilot
from armrest_reference import measure_palms, palm_regions, physical_pass


def replay():
    root = pilot.HERE
    result = root / "results" / "pilot"
    capture = root / "captures" / "probes" / "wrong_auxiliary"
    provenance = pilot.read(capture / "reference.json")
    row = next(r for r in pilot.read(root/"references/pilot.json")["examples"]
               if r["id"] == provenance["target"])
    dirty = capture / "views"
    original = root / "captures" / "cases" / row["id"] / "views"
    changed = pilot.read(dirty / "cameras.json")
    camera_ids = [camera["id"] for camera in changed]
    clean_cameras = sorted(pilot.read(original/"cameras.json"), key=lambda c:c["id"])
    assert changed == [clean_cameras[i] for i in pilot.TRIPLETS["alternate"]]
    for cam in changed:
        image = cam["image"]
        if (pilot.digest(dirty/image) != provenance["images"][image]
                or (pilot.digest(original/image) == provenance["images"][image])
                   != (cam["id"] != provenance["replaced_camera"])):
            raise ValueError("Probe must change exactly one auxiliary image")
    asset_dir = root/"furniture"/row["furniture"]
    asset = pilot.feet.geometry(asset_dir)
    body = pilot.source()[0].body
    regions = palm_regions(body)
    gold_q,gold_t = pilot.load_pose(root/row["pose_file"])
    ref_vertices,ref_joints = body(torch.from_numpy(gold_q),torch.from_numpy(gold_t))
    ref_palm = measure_palms(ref_vertices.numpy(),asset,regions)["right"]
    results = {}
    with TemporaryDirectory(dir=result) as scratch:
        work = Path(scratch)
        clean = work/"clean_input"
        pilot.write(clean/"cameras.json", changed)
        copyfile(original/"registration.json",clean/"registration.json")
        for cam in changed:
            dst = clean / cam["image"]
            dst.parent.mkdir(exist_ok=True,parents=True)
            copyfile(original/cam["image"], dst)
        poses = {}
        for name,source in (("clean",clean),("wrong_auxiliary",dirty)):
            output = work/name
            pilot.predict(source,asset_dir,output)
            checked = pilot.read(output/"checks.json")
            with np.load(output/"mesh.npz") as mesh:
                joints = mesh["joints_m"]
            with np.load(result/"meshes"/"alternate"/row["id"]/"mesh.npz") as before:
                if name == "clean":
                    np.testing.assert_allclose(joints,before["joints_m"],atol=.00002,rtol=0)
            poses[name] = joints
            palms = checked["palms"]
            contact_ok = palms["right"]["contact"] and not palms["left"]["contact"]
            physical = physical_pass(checked["geometry"])
            results[name] = dict(palms=palms,contact_ok=contact_ok,physical=physical,
                contact_probability=checked["predicted_contact"],
                right_wrist_error_mm=float(np.linalg.norm(joints[21]-ref_joints[21].numpy())*1000),
                right_palm_vertical_error_mm=1000*(palms["right"]["palm_z_m"]-ref_palm["palm_z_m"]),
                ground_penetration_mm=checked["geometry"]["ground_penetration_mm"])
            final = result/"probe"/name
            final.mkdir(exist_ok=True,parents=True)
            for file in ("pose.npz","mesh.npz","checks.json"):
                copyfile(output/file, final/file)
        shift = 1000*(poses["wrong_auxiliary"][21]-poses["clean"][21])
    pilot.write(result/"probe.json",dict(target=row["id"], camera_ids=camera_ids,
                changed_camera=provenance["replaced_camera"],results=results,
                wrong_minus_clean_right_wrist_xyz_mm=shift.tolist()))
    print({k:(v["right_wrist_error_mm"],v["right_palm_vertical_error_mm"],
              v["contact_ok"],v["physical"]) for k,v in results.items()})


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    replay()
