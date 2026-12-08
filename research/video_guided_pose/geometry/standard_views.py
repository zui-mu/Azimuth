"""Run frozen DWPose and G1 on calibrated front, left-side and overhead RGB."""

import argparse
from pathlib import Path

import numpy as np
import torch

from azimuth.geometry import Camera, look_at
from ..asset_contract import sha256
from ..assets.roundtrip import read_json
from ..camera.track import FOCAL, HEIGHT, WIDTH
from ..observations.keypoints import detect_observations, load_detector, load_observations, save_observations
from .coarse import fit_calibrated


FRAME_IDS = ("front", "left_side", "top")


def standard_cameras():
    # Fixed table framing in the furniture frame, before any image inference.
    aim = np.array([0., .24, .82])
    radius = 4.1
    front = look_at(FRAME_IDS[0], aim+[0, radius, 0], aim, WIDTH, HEIGHT, FOCAL)
    side = look_at(FRAME_IDS[1], aim+[-radius, 0, 0], aim, WIDTH, HEIGHT, FOCAL)
    rotation = np.diag([1., -1., -1.])
    top = Camera(FRAME_IDS[2], front.K, rotation, -rotation @ (aim+[0, 0, radius]), WIDTH, HEIGHT)
    return [dict(c.calibration(), pixel_from_source=np.eye(3).tolist()) for c in (front, side, top)]


def reconstruct(camera_lock, rgb, template, dwpose_weights, output):
    lock = read_json(camera_lock)
    rows = lock["cameras"]
    if len(rows) != 3 or tuple(row["id"] for row in rows) != FRAME_IDS:
        raise ValueError("Expected exactly the three distinct standard-view frame IDs in order")
    if len(set(lock["rgb_sha256"])) != 3:
        raise ValueError("Standard views require three distinct images")
    for row, expected in zip(rows, lock["rgb_sha256"], strict=True):
        if sha256(rgb/f"{row['id']}.png") != expected:
            raise ValueError(f"RGB and camera lock disagree for {row['id']}")
    detector, hashes = load_detector(dwpose_weights)
    observed, raw = detect_observations(rows, rgb, detector)
    path = save_observations(output/"observations", rows, observed, "DWPose", raw=raw, weights=hashes)
    return fit_calibrated(path, template, output, load_observations(path, expected_views=3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("camera-lock", "rgb", "template", "dwpose-weights", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    result = reconstruct(args.camera_lock, args.rgb, args.template, args.dwpose_weights, args.output)
    print(f"{result['status']}: {result['triangulated']} of 12 joints")
    return 0 if result["status"] == "fit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
